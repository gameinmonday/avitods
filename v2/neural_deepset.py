"""Small set-conditioned neural ranking ensemble. Select on day three only."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "v2" / "neural"
sys.path.insert(0, str(ROOT))
import nn as features
from evaluate import PreparedNDCG, group_starts, standardize_by_query, paired_delta, blend_scores

SEEDS = (418, 971, 6082)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


class SetRanker(nn.Module):
    def __init__(self, width, n_words, cat_sizes):
        super().__init__()
        dim = 12
        self.words = nn.EmbeddingBag(n_words, dim, mode="mean", padding_idx=0, sparse=True)
        nn.init.normal_(self.words.weight, 0, .13)
        with torch.no_grad():
            self.words.weight[0].zero_()
        self.cats = nn.ModuleList(nn.Embedding(n, 6, padding_idx=0) for n in cat_sizes)
        self.bottom = nn.Sequential(nn.Linear(width + 3 * dim + 6 * len(cat_sizes), 56),
                                    nn.LayerNorm(56), nn.SiLU(), nn.Dropout(.13))
        self.terms = nn.Linear(56, 16)
        self.intent = nn.Linear(56, 1)
        self.top = nn.Sequential(nn.Linear(56 + 16 * 4, 48), nn.LayerNorm(48), nn.SiLU(),
                                 nn.Dropout(.14), nn.Linear(48, 3))
        self.skip = nn.Linear(56, 1)
        self.text_drop = nn.Dropout(.24)

    def forward(self, num, cat, q, t, context, query, local, q_counts, l_counts):
        qe, te = self.words(q), self.words(t)
        words = self.text_drop(torch.cat([qe, te, qe * te], dim=1))
        hidden = self.bottom(torch.cat([num, words, *[c(cat[:, j]) for j, c in enumerate(self.cats)]], dim=1))
        terms = self.terms(hidden).tanh()
        ng, nl = len(q_counts), len(l_counts)
        global_mean = torch.zeros(ng, 16).index_add_(0, query, terms) / q_counts[:, None]
        # Forecast which titles dominate buyer intent using pCTR and past views.
        weight = (self.intent(hidden).flatten().clamp(-3, 3) + .55 * context[:, 0] + .7 * context[:, 1]).exp()
        norm = torch.zeros(ng).index_add_(0, query, weight).clamp_min(1e-6)
        intent = torch.zeros(ng, 16).index_add_(0, query, weight[:, None] * terms) / norm[:, None]
        # Candidate's location peers are pooled separately, with shrinkage for rare locations.
        local_sum = torch.zeros(nl, 16).index_add_(0, local, terms)
        loc_mean = (local_sum[local] + 3 * global_mean[query]) / (3 + l_counts[local, None])
        head = self.top(torch.cat([hidden, terms - global_mean[query], terms * intent[query],
                                   terms - loc_mean, intent[query] - global_mean[query]], dim=1))
        main = head[:, 0] + self.skip(hidden).flatten() + .33 * context[:, 0]
        return main, head[:, 1], head[:, 2]


class Split:
    def __init__(self, key):
        self.key = key
        path = ROOT / "fold2" if key == "fold2" else ROOT
        features.ROOT, features.CACHE = path, path / "nn_cache"
        def load(name):
            return np.load(path / "cache" / (name + ".npy"), mmap_mode="r")
        self.y = load("y_train")
        self.day = load("day_train")
        self.g = {"train": load("g_train")}
        self.g["test"] = self.g["train"] if key == "valid" else load("g_test")
        self.starts = {p: group_starts(v) for p, v in self.g.items()}
        self.sizes = {p: np.diff(np.r_[s, len(self.g[p])]) for p,s in self.starts.items()}
        self.source = "train" if key == "valid" else "test"
        parts = ["train"] if key == "valid" else ["train", "test"]
        fit = self.day < 3 if key == "valid" else np.ones(len(self.day), dtype=bool)
        self.X, self.cats, self.cat_sizes = features.numeric_features(parts, np.flatnonzero(fit), "semantic")
        self.tables, self.ids = features.text_reader(parts)
        self.words = int((features.CACHE / "vocab_size").read_text())
        self.prior, self.location = {}, {}
        names = json.loads((path / "cache" / "names.json").read_text())
        for part in parts:
            raw = load("X_" + part)
            p = np.nan_to_num(raw[:, names.index("pctr_z")]).clip(-4, 4)
            h = np.nan_to_num(raw[:, names.index("user_item_views_7d")]).clip(0, 3)
            self.prior[part] = np.column_stack([p, np.log1p(h)])
            self.location[part] = np.nan_to_num(raw[:, names.index("location_id")]).astype(np.int32)
        st = self.starts["train"]
        pos = np.add.reduceat(self.y > 0, st, dtype=np.int32)
        ctr = np.add.reduceat(self.y == 3, st, dtype=np.int32)
        cs = np.r_[0, (1 / np.log2(np.arange(2, 12))).cumsum()]
        self.idcg = (cs[pos.clip(0,10)] + 2 * cs[ctr.clip(0,10)]).astype(np.float32)
        self.active = np.flatnonzero(fit[st] & (pos > 0) & (self.sizes["train"] > 1))
        self.predict_groups = np.flatnonzero(self.day[st] >= 3) if key == "valid" else np.arange(len(self.starts["test"]))
        self.score_group = (self.g["train"][self.day >= 3] if key == "valid" else self.g["test"])
        if key == "valid":
            d3 = self.day == 3
            self.tune = self.day[self.day >= 3] == 3
            self.metric = PreparedNDCG(self.g["train"][d3], load("item_train")[d3], self.y[d3])
            self.previous = blend_scores(self.score_group, load("pred_boost_valid"), load("pred_nn_valid"), .6)

    def batch(self, part, groups):
        starts, sizes = self.starts[part], self.sizes[part][groups]
        query = np.repeat(np.arange(len(groups)), sizes)
        rows = (starts[groups] - (sizes.cumsum() - sizes))[query] + np.arange(len(query))
        loc = self.location[part][rows]
        _, loc_id, loc_count = np.unique((query.astype(np.int64)<<32) + loc, return_inverse=True, return_counts=True)
        args = [self.X[part][rows].astype(np.float32)/32, self.cats[part][rows],
                *[table[col[rows]] for table,col in zip(self.tables, self.ids[part])],
                self.prior[part][rows], query, loc_id, sizes.astype(np.float32), loc_count.astype(np.float32)]
        return rows, [torch.from_numpy(a) for a in args]


def fit_seed(data, seed, epochs, save_epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ranker = SetRanker(data.X["train"].shape[1], data.words, data.cat_sizes)
    dense = [p for n,p in ranker.named_parameters() if n != "words.weight"]
    opt = torch.optim.AdamW(dense, lr=.0008, weight_decay=.04)
    word_opt = torch.optim.SparseAdam(ranker.words.parameters(), lr=.00045)
    ema = [p.detach().clone() for p in dense]
    for epoch in range(1, epochs + 1):
        ranker.train()
        order = rng.permutation(data.active)
        for start in range(0,len(order),96):
            groups = order[start:start+96]
            rows, args = data.batch("train", groups)
            y = torch.from_numpy(data.y[rows].astype(np.float32))
            q = args[-4]
            g_max = len(groups)
            logits, open_logit, contact_logit = ranker(*args)
            raw = logits.clamp(-10,10)
            denom = torch.zeros(g_max).scatter_add_(0, q, raw.exp()).log()
            weight = y / torch.from_numpy(data.idcg[groups])[q]
            loss = -(weight * (raw - denom[q])).sum() / g_max
            # Auxiliary outcomes regularize the ranking trunk. A contact also counts as an open.
            open_loss = F.binary_cross_entropy_with_logits(open_logit, (y>0).float(), pos_weight=torch.tensor(5.))
            contact_loss = F.binary_cross_entropy_with_logits(contact_logit, (y==3).float(), pos_weight=torch.tensor(12.))
            loss = loss + .20 * open_loss + .06 * contact_loss
            opt.zero_grad(set_to_none=True)
            word_opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            word_opt.step()
            with torch.no_grad():
                for avg, p in zip(ema, dense):
                    avg.lerp_(p, .022)
        if epoch not in save_epochs:
            continue
        ranker.eval()
        with torch.no_grad():
            backup = [p.detach().clone() for p in dense]
            for p, avg in zip(dense, ema):
                p.copy_(avg)
            parts = []
            for start in range(0,len(data.predict_groups),160):
                _, args = data.batch(data.source, data.predict_groups[start:start+160])
                pred = ranker(*args)[0].numpy()
                parts.append(pred)
            result = np.concatenate(parts)
            for p, old in zip(dense, backup):
                p.copy_(old)
        assert np.isfinite(result).all() and len(result) == len(data.score_group)
        np.save(OUT / f"{data.key}_{seed}_ep{epoch}.npy", result)
        if data.key == "valid":
            score = data.metric.mean(result[data.tune])
            print(data.key, seed, epoch, round(score,7), flush=True)


def combine(data, epochs):
    preds = []
    for seed in SEEDS:
        for epoch in epochs:
            p = np.load(OUT / f"{data.key}_{seed}_ep{epoch}.npy")
            preds.append(standardize_by_query(data.score_group, p))
    return np.mean(np.stack(preds), axis=0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["valid","fold2","test"])
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    data = Split(args.stage)
    if args.stage == "valid":
        for seed in SEEDS:
            fit_seed(data, seed, 4, [1,2,3,4])
        trials = []
        baseline = data.metric.per_query(data.previous[data.tune])
        for epochs in ((1,2),(2,3),(3,4)):
            pred = combine(data, epochs)
            score = data.metric.mean(pred[data.tune])
            for w in (.25,.5,.75):
                mixed = blend_scores(data.score_group, data.previous, pred, w)
                scores = data.metric.per_query(mixed[data.tune])
                lift = paired_delta(scores, baseline)
                trials.append((float(np.nanmean(scores)), epochs, w, score, lift))
        best, epochs, weight, individual, delta = max(trials,key=lambda t:t[0])
        report = {"seeds": SEEDS, "epochs":epochs,"weight":weight, "day3_candidate":individual,
                  "day3_previous":float(np.nanmean(baseline)), "day3_mix":best, "day3_delta":delta, "grid":trials}
        (OUT/"choice.json").write_text(json.dumps(report,indent=2))
        print(json.dumps({k:v for k,v in report.items() if k != "grid"}), flush=True)
    else:
        chosen = json.loads((OUT/"choice.json").read_text())
        epochs = chosen["epochs"]
        for seed in SEEDS:
            fit_seed(data,seed,max(epochs),epochs)
    np.save(OUT/f"pred_{args.stage}.npy", combine(data, epochs))


if __name__ == "__main__":
    main()
