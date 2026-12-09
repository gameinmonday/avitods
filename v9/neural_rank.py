"""Chronological listwise residual on top of the published 99/1 V3/tiny blend."""
import argparse
from dataclasses import dataclass
import hashlib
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
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, group_starts, paired_delta, standardize_by_query
from v8.data import load_split

OUT = ROOT / "results_v9/neural"
RECIPE = Path(__file__).with_name("neural_recipe.json")
CFG = json.loads(RECIPE.read_text())
torch.set_num_threads(1)


def tiny_scores(day, split):
    if day in (0, 1):
        folder = ROOT / f"results_all_days/input/day{day}"
        if not np.array_equal(np.load(folder / "rows.npy"), split.rows):
            raise ValueError("Tiny and V3 row mappings disagree")
        return np.load(folder / "tiny.npy")
    if day == "test":
        return np.load(ROOT / "v6/tiny/pred_test.npy")
    if day == 2:
        return np.load(ROOT / "v6/tiny/pred_early.npy")
    covered = np.flatnonzero(np.load(ROOT / "cache/valid_mask.npy"))
    ix = np.searchsorted(covered, split.rows)
    if not np.array_equal(covered[ix], split.rows):
        raise ValueError("Validation score alignment failed")
    return np.load(ROOT / "v6/tiny/pred_valid.npy", mmap_mode="r")[ix]


def rank(values, group, item, starts, sizes):
    order = np.lexsort((item, -values, group))
    result = np.empty(len(order), dtype=np.int32)
    result[order] = np.arange(len(order)) - np.repeat(starts, sizes)
    return result, order


def group_features(split, tiny):
    starts = group_starts(split.group)
    sizes = np.diff(np.r_[starts, len(split.group)])
    z_v3 = standardize_by_query(split.group, split.incumbent)
    z_tiny = standardize_by_query(split.group, tiny)
    anchor = 0.99 * z_v3 + 0.01 * z_tiny
    ranks, order = rank(anchor, split.group, split.item, starts, sizes)
    tiny_rank, _ = rank(z_tiny, split.group, split.item, starts, sizes)
    tree_rank, _ = rank(split.z[:,5], split.group, split.item, starts, sizes)
    neural_rank, _ = rank(split.z[:,2], split.group, split.item, starts, sizes)
    ordered = anchor[order]
    disagreement = split.z.std(1)
    total = lambda x: np.add.reduceat(x, starts)
    five = np.minimum(5, sizes)
    top = ordered[starts]
    second = ordered[starts + np.minimum(1, sizes-1)]
    tenth = ordered[starts + np.minimum(9, sizes-1)]
    context = np.column_stack((
        np.log1p(sizes) / 4, top / 3, top-second, (top-tenth)/2,
        total(disagreement * (ranks < 5)) / five,
        total((tree_rank < 5) & (neural_rank < 5)) / five,
        total((tiny_rank < 5) & (ranks < 5)) / five,
        total(np.square(split.z[:,5]-split.z[:,6]))/sizes
    ))
    deltas = np.column_stack((split.z - z_v3[:,None], z_tiny-z_v3))
    shape = np.column_stack((z_v3, np.log1p(ranks)/3, np.log1p(tiny_rank)/3, disagreement))
    features = np.clip(np.column_stack((deltas, shape, np.repeat(context, sizes, axis=0))), -5, 5)
    return features.astype("float32"), anchor, ranks, starts, sizes


@dataclass
class TrainDay:
    x: np.ndarray
    anchor: np.ndarray
    gain: np.ndarray
    sizes: np.ndarray
    pair_pos: np.ndarray
    pair_neg: np.ndarray
    pair_weight: np.ndarray
    pair_sizes: np.ndarray


def train_view(x, anchor, ranks, starts, sizes, y):
    take = (np.maximum.reduceat(y, starts)>0) & (sizes>1)
    sel = np.repeat(take, sizes)
    selected_sizes = sizes[take]
    discount = 1.0 / np.log2(np.arange(2, 12))
    prefix = np.r_[0.0, discount.cumsum()]
    contacts = np.minimum(10, np.add.reduceat((y==3).astype(int), starts))
    opens = np.minimum(10-contacts, np.add.reduceat((y==1).astype(int), starts))
    ideal = 2*prefix[contacts] + prefix[contacts+opens]
    gains = (y[sel] / np.repeat(ideal[take], selected_sizes)).astype("float32")
    pp, nn_, ww, sizes_pairs = [], [], [], []
    for lo, n in zip(starts[take], selected_sizes):
        labels = y[lo:lo+n]
        pos = np.flatnonzero(labels > 0)
        rank_ = ranks[lo:lo+n]
        candidates = np.flatnonzero(rank_ < CFG["hard_rivals"])
        a, b = np.where(labels[pos,None] > labels[candidates][None,:])
        a, b = pos[a], candidates[b]
        disc = np.r_[discount, 0.0][np.minimum(rank_, 10)]
        w = (labels[a].astype(float) - labels[b]) * np.abs(disc[a]-disc[b])
        use = w>0
        w = w[use]
        pp.append(a[use]); nn_.append(b[use])
        ww.append(w / max(w.sum(), 1e-12))
        sizes_pairs.append(len(w))
    return TrainDay(x[sel], anchor[sel].astype("float32"), gains, selected_sizes,
                    np.concatenate(pp), np.concatenate(nn_), np.concatenate(ww).astype("float32"),
                    np.asarray(sizes_pairs, dtype=np.int64))


class Residual(nn.Module):
    def __init__(self, feature_count):
        super().__init__()
        self.linear = nn.Linear(9, 1, bias=False)
        self.hidden = nn.Sequential(nn.Linear(feature_count, 16), nn.SiLU(), nn.Dropout(.10),
                                    nn.Linear(16, 8), nn.SiLU(), nn.Linear(8, 1))
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.hidden[-1].weight)
        nn.init.zeros_(self.hidden[-1].bias)

    def forward(self, features):
        return .35 * torch.tanh((self.linear(features[:,:9]) + self.hidden(features)).flatten())


def expand(starts, lengths):
    offsets = np.cumsum(lengths) - lengths
    return np.repeat(starts-offsets, lengths) + np.arange(lengths.sum())


def fit_model(previous):
    def join(name):
        return np.concatenate([getattr(d,name) for d in previous])
    x, anchor, gain = [torch.from_numpy(join(key)) for key in ("x", "anchor", "gain")]
    sizes = join("sizes")
    pair_pos, pair_neg, pair_w = [join(key) for key in ("pair_pos", "pair_neg", "pair_weight")]
    pair_sizes = join("pair_sizes")
    starts = np.cumsum(sizes)-sizes
    pair_starts = np.cumsum(pair_sizes)-pair_sizes
    torch.manual_seed(CFG["seed"])
    model = Residual(x.shape[1])
    optim = torch.optim.AdamW(model.parameters(), lr=CFG["learning_rate"], weight_decay=CFG["adamw_weight_decay"])
    rng = np.random.default_rng(CFG["seed"])
    batch = CFG["queries_per_batch"]
    for _ in range(CFG["epochs"]):
        order = rng.permutation(len(sizes))
        for lo in range(0,len(order),batch):
            q = order[lo:lo+batch]
            lengths = sizes[q]
            rows = expand(starts[q], lengths)
            gid = torch.from_numpy(np.repeat(np.arange(len(q)),lengths))
            offsets = np.cumsum(lengths)-lengths
            correction = model(x[rows])
            logits = CFG["logit_scale"]*(anchor[rows] + correction)
            maximum = torch.full((len(q),), -torch.inf)
            maximum.scatter_reduce_(0,gid,logits.detach(),reduce="amax",include_self=True)
            stable = logits - maximum[gid]
            normalizer = torch.zeros(len(q)).index_add_(0,gid,torch.exp(stable)).log()
            ce = (gain[rows]*(normalizer[gid]-stable)).sum()/len(q)
            count = pair_sizes[q]
            pairs = expand(pair_starts[q], count)
            base = np.repeat(offsets,count)
            margin = logits[base+pair_pos[pairs]]-logits[base+pair_neg[pairs]]
            pair = (torch.from_numpy(pair_w[pairs])*F.softplus(-margin)).sum()/len(q)
            loss = ce + CFG["pair_loss_weight"]*pair + CFG["correction_l2"]*correction.square().mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
    return model.eval()


def apply_model(model,x,anchor):
    scores = anchor.copy()
    if model is not None:
        with torch.inference_mode():
            for start in range(0,len(x),32768):
                subset = slice(start,start+32768)
                scores[subset] += model(torch.from_numpy(x[subset])).numpy()
    return scores


def report_per_query(leaf, values, refs):
    report = {"ndcg":float(values[leaf].mean()),"eligible":int(leaf.sum())}
    for name in refs:
        reference = refs[name][leaf]
        report[name] = {"ndcg":float(reference.mean()),**paired_delta(values[leaf], reference)}
    return report


def run(days, production=False):
    OUT.mkdir(exist_ok=True,parents=True)
    earlier = []
    per, first, second = [], [], []
    reports = {}
    recipe_hash = hashlib.sha256(RECIPE.read_bytes()).hexdigest()
    for day in range(max(days)+1):
        t = time.monotonic()
        split = load_split(day,labels=False)
        x, anchor, ranks, starts, sizes = group_features(split,tiny_scores(day,split))
        if day in days:
            model = fit_model(earlier) if earlier else None
            scores = apply_model(model,x,anchor)
            np.save(OUT / f"day{day}.npy",scores)
            if model is not None:
                torch.save(model.state_dict(), OUT / f"day{day}.pt")
        # Evaluation/next-fold labels enter only after scoring the entire current day.
        y = np.load(ROOT/"cache/y_train.npy",mmap_mode="r")[split.rows]
        if day in days:
            metric = PreparedNDCG(split.group,split.item,y)
            v, v3, blend = map(metric.per_query,(scores,split.incumbent,anchor))
            good = np.isfinite(v)
            refs = {"v3":v3,"blend99_1":blend}
            report = report_per_query(good,v,refs)
            report.update(fit_days=list(range(day)), scored_rows=len(x), elapsed=round(time.monotonic()-t,2),
                          file=f"day{day}.npy", recipe_sha256=recipe_hash)
            reports[str(day)] = report
            per.append(v[good]); first.append(v3[good]); second.append(blend[good])
            print(json.dumps({str(day):report}),flush=True)
        if day < max(days) or production:
            earlier.append(train_view(x,anchor,ranks,starts,sizes,y))
        del split,x,anchor,y
    flat = np.concatenate(per)
    reports["pooled"] = report_per_query(np.ones(len(flat),bool),flat,
                                         {"v3":np.concatenate(first),"blend99_1":np.concatenate(second)})
    fitted = [i for i, day in enumerate(days) if day > 0]
    if fitted:
        vals, ref_v3, ref_blend = [np.concatenate([series[i] for i in fitted])
                                   for series in (per, first, second)]
        reports["fitted_days_pooled"] = report_per_query(
            np.ones(len(vals),bool), vals, {"v3":ref_v3, "blend99_1":ref_blend})
    (OUT/("report.json" if days==list(range(5)) else "report_"+"_".join(map(str,days))+".json")).write_text(
        json.dumps(reports,indent=2,allow_nan=False)+"\n")
    if production:
        model = fit_model(earlier)
        split = load_split("test")
        x, anchor, *_ = group_features(split,tiny_scores("test",split))
        np.save(OUT/"test.npy",apply_model(model,x,anchor))
        torch.save(model.state_dict(),OUT/"test.pt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--days", nargs="+", type=int, default=list(range(5)))
    cli.add_argument("--production", action="store_true")
    args = cli.parse_args()
    if any(d not in range(5) for d in args.days) or args.production and args.days!=list(range(5)):
        cli.error("Use days 0-4; full chronology is required before production")
    run(sorted(set(args.days)), args.production)
