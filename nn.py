"""Listwise neural ranker with trainable Russian query and title word embeddings."""
import argparse
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "nn_cache"
DATA_DIR = ROOT / "data"
TOKEN_RE = re.compile(r"[a-zа-яё]+|\d+(?:[.,]\d+)?", re.I)


def words(s):
    return [w[:5] if len(w) > 5 and not w[0].isdigit() else w for w in TOKEN_RE.findall(s.lower().replace("ё", "е"))]


def prepare_tokens(validation_day):
    text_ids = {"query": {}, "title": {}}
    seen_fit_ids = {k: set() for k in text_ids}
    word_frequency = Counter()
    for part in ["train", "test"]:
        ids = {column: [] for column in text_ids}
        for frame in pd.read_csv(DATA_DIR / f"{part}.csv.gz", usecols=[*ids, "day"], chunksize=120000, keep_default_na=False):
            for column, texts in text_ids.items():
                inverse, unique = pd.factorize(frame[column], sort=False)
                unique_idx = np.empty(len(unique), dtype=np.int32)
                eligible = np.zeros(len(unique), dtype=bool)
                if part == "train":
                    early = frame["day"].to_numpy() < validation_day
                    eligible = np.bincount(inverse[early], minlength=len(unique)) > 0
                for j, s in enumerate(unique):
                    idx = texts.get(s)
                    if idx is None:
                        idx = len(texts)
                        texts[s] = idx
                    if eligible[j] and idx not in seen_fit_ids[column]:
                        word_frequency.update(words(s))
                        seen_fit_ids[column].add(idx)
                    unique_idx[j] = idx
                ids[column].append(unique_idx[inverse])
        for column, arrays in ids.items():
            np.save(CACHE / f"{part}_{column}.npy", np.concatenate(arrays))
    vocab = {w: i + 2 for i, (w, _) in enumerate(word_frequency.most_common(32000))}
    for column, max_len in [("query", 8), ("title", 12)]:
        table = np.zeros((len(text_ids[column]), max_len), dtype=np.int32)
        for s, i in text_ids[column].items():
            tokens = [vocab.get(w, 1) for w in words(s)[:max_len]]
            table[i, :len(tokens)] = tokens
        np.save(CACHE / f"{column}_words.npy", table)
    (CACHE / "vocab_size").write_text(str(len(vocab) + 2))
    print("Neural text vocabulary prepared from early texts", {c: len(v) for c, v in seen_fit_ids.items()}, len(vocab), flush=True)




def load_array(name):
    return np.load(ROOT / "cache" / (name + ".npy"), mmap_mode="r")


def get_feature_blocks(part, is_final, variant):
    meta = ROOT / "cache"
    blocks = [(load_array("X_" + part), json.loads((meta / "names.json").read_text()))]
    blocks.append((load_array("text_" + part), json.loads((meta / "text_names.json").read_text())))
    if variant != "original":
        blocks.append((load_array("relative_" + part), json.loads((meta / "relative_names.json").read_text())))
    if variant == "semantic":
        for prefix in ("context", "latent"):
            blocks.append((load_array(prefix + "_" + part), json.loads((meta / (prefix + "_names.json")).read_text())))
    history = load_array("history_" + part)
    if part == "train" and not is_final:
        history = np.array(history)
        history[load_array("valid_mask")] = load_array("history_valid")
    blocks.append((history, json.loads((meta / "history_names.json").read_text())))
    return blocks


def numeric_features(parts, fit_rows, variant):
    """Fit bounded empirical feature transforms on a sample of the training fold."""
    blocks = {part: get_feature_blocks(part, "test" in parts, variant) for part in parts}
    outputs = {}
    cat_arrays = {}
    names = [name for _, names in blocks["train"] for name in names]
    for part in parts:
        n = len(blocks[part][0][0])
        outputs[part] = np.empty((n, len(names)), dtype=np.int8)
        cat_arrays[part] = []
    rng = np.random.default_rng(42)
    sample_rows = np.sort(rng.choice(fit_rows, min(85000, fit_rows.size), replace=False))
    quantiles = np.array([0, .001, .01, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99, .999, 1.])
    levels = np.array([-90, -73, -55, -40, -30, -20, -13, -6, 0, 6, 13, 20, 30, 40, 55, 73, 90])
    k = 0
    cat_sizes = []
    for block_id, (train, block_names) in enumerate(blocks["train"]):
        sample = np.array(train[sample_rows])
        for j, name in enumerate(block_names):
            column = sample[:, j]
            finite = column[np.isfinite(column)]
            if name in {"location_id", "category"}:
                unique, counts = np.unique(finite, return_counts=True)
                known = unique[counts >= 3]
                if len(known) < 2:
                    continue
                for part in parts:
                    v = blocks[part][block_id][0][:, j]
                    indices = np.searchsorted(known, v)
                    matches = known[indices.clip(0, len(known) - 1)] == v
                    cat_arrays[part].append(np.where(matches, indices + 1, 0).astype(np.int32))
                cat_sizes.append(1 + len(known))
                continue
            if len(finite) < 2:
                continue
            knots = np.quantile(finite, quantiles)
            unique, first, counts = np.unique(knots, return_index=True, return_counts=True)
            if len(unique) == 1 and np.isfinite(column).all():
                continue
            centers = np.array([levels[start:start + size].mean() for start, size in zip(first, counts)])
            for part in parts:
                v = blocks[part][block_id][0][:, j]
                transformed = np.interp(v, unique, centers)
                transformed[~np.isfinite(v)] = -118
                outputs[part][:, k] = np.rint(transformed).astype(np.int8)
            k += 1
    print("Neural numeric features", k, "category vocabulary sizes", cat_sizes, flush=True)
    for part in parts:
        outputs[part] = outputs[part][:, :k]
        cat_arrays[part] = (np.column_stack(cat_arrays[part]) if cat_arrays[part]
                            else np.empty((len(outputs[part]), 0), dtype=np.int32))
    return outputs, cat_arrays, cat_sizes


def text_reader(parts):
    tables = [np.load(CACHE / f"{column}_words.npy", mmap_mode="r") for column in ("query", "title")]
    ids = {part: [np.load(CACHE / f"{part}_{column}.npy", mmap_mode="r") for column in ("query", "title")] for part in parts}
    return tables, ids


def train_model(final=False, maximum_epochs=10, variant="original", validation_day=3, fixed_epochs=None):
    import torch
    from torch import nn
    from evaluate import PreparedNDCG, group_starts

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    regularized = variant != "original"
    suffix = {"original": "", "regularized": "_reg", "semantic": "_sem"}[variant]
    seed = 332 if regularized else 187
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    started = time.monotonic()
    g, y, day = (load_array(v) for v in ("g_train", "y_train", "day_train"))
    valid = load_array("valid_mask")
    fit = np.ones(len(g), dtype=bool) if final else day < validation_day
    fit_rows = np.flatnonzero(fit)
    parts = ["train", "test"] if final else ["train"]
    X, cats, cat_sizes = numeric_features(parts, fit_rows, variant)
    tables, ids = text_reader(parts)
    n_words = int((CACHE / "vocab_size").read_text())
    class RankNet(nn.Module):
        def __init__(self):
            super().__init__()
            embedding_dim = 12
            self.words = nn.EmbeddingBag(n_words, embedding_dim, mode="mean", padding_idx=0, sparse=True)
            nn.init.normal_(self.words.weight, 0, .15)
            with torch.no_grad():
                self.words.weight[0].zero_()
            self.cat_embeddings = nn.ModuleList(nn.Embedding(size, 6, padding_idx=0) for size in cat_sizes)
            n_inputs = X["train"].shape[1] + embedding_dim * 3 + len(cat_sizes) * 6
            self.hidden = nn.Sequential(nn.Linear(n_inputs, 80), nn.LayerNorm(80), nn.SiLU(),
                                        nn.Dropout(.10), nn.Linear(80, 48), nn.SiLU(),
                                        nn.Dropout(.08), nn.Linear(48, 1))
            self.skip = nn.Linear(n_inputs, 1)
            self.word_dropout = nn.Dropout(.15)

        def forward(self, num, category, query, title):
            q, t = self.words(query), self.words(title)
            lexical = self.word_dropout(torch.cat([q, t, q * t], dim=1))
            cols = [num, lexical]
            for j, emb in enumerate(self.cat_embeddings):
                cols.append(emb(category[:, j]))
            combined = torch.cat(cols, dim=1)
            score = (self.hidden(combined) + self.skip(combined)).flatten()
            if variant == "semantic":
                # First input is the fit-fold quantile transform of pctr.
                score = score + .35 * num[:, 0]
            return score

    model = RankNet()
    optim = torch.optim.AdamW([p for n, p in model.named_parameters() if n != "words.weight"],
                              lr=.0009 if regularized else .0014, weight_decay=.025)
    text_optim = torch.optim.SparseAdam(model.words.parameters(), lr=.0008 if regularized else .012)
    ema = {n: p.detach().clone() for n, p in model.named_parameters() if regularized and n != "words.weight"}
    starts = group_starts(g)
    sizes = np.diff(np.r_[starts, len(g)])
    n_pos = np.add.reduceat(y > 0, starts, dtype=np.int32)
    n_contact = np.add.reduceat(y == 3, starts, dtype=np.int32)
    dc = np.r_[0, (1 / np.log2(np.arange(2, 12))).cumsum()]
    ideal = dc[np.minimum(n_pos, 10)] + 2 * dc[np.minimum(n_contact, 10)]
    eligible = np.flatnonzero(fit[starts] & (n_pos > 0) & (sizes > 1))
    print("Neural ranking queries", eligible.size, "rows", sizes[eligible].sum(), flush=True)

    def inputs(part, rows):
        return [torch.from_numpy(X[part][rows].astype(np.float32) / 32), torch.from_numpy(cats[part][rows]),
                *[torch.from_numpy(table[col[rows]]) for table, col in zip(tables, ids[part])]]

    def predict(part, rows):
        model.eval()
        params = dict(model.named_parameters())
        original = {n: params[n].detach().clone() for n in ema}
        with torch.no_grad():
            for n, value in ema.items():
                params[n].copy_(value)
        score = np.empty(len(rows), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(rows), 8192):
                batch = rows[i:i + 8192]
                score[i:i + len(batch)] = model(*inputs(part, batch)).numpy()
        with torch.no_grad():
            for n, value in original.items():
                params[n].copy_(value)
        return score

    def train_epoch():
        model.train()
        order = rng.permutation(eligible)
        for i in range(0, len(order), 96):
            groups = order[i:i + 96]
            counts = sizes[groups]
            group = np.repeat(np.arange(len(groups)), counts)
            offsets = np.arange(group.size) - (counts.cumsum() - counts)[group]
            rows = starts[groups][group] + offsets
            labels = y[rows]
            neg_keep_prob = np.minimum(1, 22 / np.maximum(1, counts - n_pos[groups]))
            keep = (labels > 0) | (rng.random(len(rows)) < neg_keep_prob[group])
            group, rows, labels = group[keep], rows[keep], labels[keep]
            correction = np.where(labels > 0, 0, -np.log(neg_keep_prob[group])).astype(np.float32)
            weights = torch.from_numpy((labels / ideal[groups][group]).astype(np.float32))
            batch_group = torch.from_numpy(group)
            logits = model(*inputs("train", rows)).clamp(-12., 12.)
            z = torch.zeros(len(groups), dtype=logits.dtype).scatter_add_(
                0, batch_group, (logits + torch.from_numpy(correction)).exp())
            loss = -(weights * (logits - z.log()[batch_group])).sum() / len(groups)
            optim.zero_grad(set_to_none=True)
            text_optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            text_optim.step()
            with torch.no_grad():
                for n, param in model.named_parameters():
                    if n in ema:
                        ema[n].lerp_(param, .025)

    if final:
        best_epoch = fixed_epochs if fixed_epochs is not None else int((CACHE / ("best_epoch" + suffix)).read_text())
        for epoch in range(1, best_epoch + 1):
            train_epoch()
            print(f"Final epoch {epoch} elapsed {time.monotonic()-started:.1f}", flush=True)
        score = predict("test", np.arange(len(X["test"])))
        np.save(ROOT / "cache" / ("pred_nn" + suffix + "_test.npy"), score)
        return
    eval_rows = np.flatnonzero(valid & (day == validation_day))
    if fixed_epochs is not None:
        for epoch in range(1, fixed_epochs + 1):
            train_epoch()
            print(f"Fixed fold epoch {epoch} elapsed {time.monotonic()-started:.1f}", flush=True)
        predictions = predict("train", eval_rows)
        np.save(ROOT / "cache" / "pred_nn_valid.npy", predictions)
        print(f"Scored day {validation_day}: {len(predictions)} rows", flush=True)
        return
    metric = PreparedNDCG(g[eval_rows], load_array("item_train")[eval_rows], y[eval_rows])
    best, best_epoch = -1, 0
    for epoch in range(1, maximum_epochs + 1):
        train_epoch()
        score = metric.mean(predict("train", eval_rows))
        print(f"Epoch {epoch} day{validation_day} NDCG {score:.8f} elapsed {time.monotonic()-started:.1f}", flush=True)
        if score > best:
            best, best_epoch = score, epoch
            torch.save({"model": model.state_dict(), "ema": ema}, CACHE / ("best" + suffix + ".pt"))
            (CACHE / ("best_epoch" + suffix)).write_text(str(epoch))
        if epoch - best_epoch >= 3:
            break
    chosen = torch.load(CACHE / ("best" + suffix + ".pt"))
    model.load_state_dict(chosen["model"])
    ema = chosen["ema"]
    pred = predict("train", np.flatnonzero(valid))
    np.save(ROOT / "cache" / ("pred_nn" + suffix + "_valid.npy"), pred)
    print(f"Selected epoch {best_epoch}, day{validation_day} NDCG {best:.8f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["tokens", "validate", "final"])
    parser.add_argument("--max-epochs", type=int, default=10)
    parser.add_argument("--variant", choices=["original","regularized", "semantic"], default="original")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--validation-day", type=int, default=3)
    parser.add_argument("--fixed-epochs", type=int)
    args = parser.parse_args()
    ROOT = args.root.resolve()
    DATA_DIR = args.data_dir.resolve() if args.data_dir else ROOT / "data"
    CACHE = ROOT / "nn_cache"
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.stage == "tokens":
        prepare_tokens(args.validation_day)
    else:
        train_model(args.stage == "final", args.max_epochs, args.variant, args.validation_day, args.fixed_epochs)
