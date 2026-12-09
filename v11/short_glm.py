"""One fixed ridge GLM using ten listing and search-list features inside the top 12."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys

for thread_env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[thread_env] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, group_starts, standardize_by_query
from v8.data import load_split
from v9.boost_residual import tiny_score, summary

OUT = ROOT / "results_v11/short_glm"
K = 12
RIDGE = .15
CORRECTION = .20
TRAIN = {"0": [], "1": [0], "2": [0, 1], "3": [0, 1, 2], "4": [0, 1, 2],
         "test": [0, 1, 2, 4]}
BLOCKS = {
    "X": ["seen_item", "user_item_hours_since_view", "price_vs_user_logcat_median_7d", "price_pct",
          "item_age_days_pct", "location_id_share"],
    "text": ["txt_idf_prefix_query_coverage"],
    "pretrained": ["navec_pool_cosine"],
    "history_context": ["substitute_cheaper_fraction", "viewed_recency_title_similarity"],
}


def frozen():
    OUT.mkdir(exist_ok=True, parents=True)
    spec = {"anchor": ".99*z(V3)+.01*z(tiny)", "cutoff": K, "l2": RIDGE, "correction_share": CORRECTION,
            "train_days": TRAIN, "raw_features_ordered": BLOCKS,
            "feature_scales": ["seen", "exp(-max(0,hours)/36)", "exp(-abs(log price vs budget))",
                               "1-price_pct", "1-age_pct", "location_share", "idf_query_word_coverage",
                               "navec_cosine", "substitute_cheaper_fraction", "viewed_recency_title_similarity"],
            "missing": "Zero for unknown signal, percentile .5 for unknown price/age; center within shortlist",
            "objective": "Conditional exponential-family loss, target mass = (open_or_contact + 2*contact)/full-slate IDCG",
            "normalization": "Average over eligible full lists then add .5*lambda*||beta||^2",
            "support": "Only original top12 may reorder; scores at rank 13 and below stay exact",
            "fit": "One deterministic L-BFGS fit. No tuning. No residual for day 0.",
            "day4": "Same fitted coefficients as day3, trained on days 0-2"}
    path = OUT / "recipe.json"
    if path.exists() and json.loads(path.read_text()) != spec:
        raise ValueError("Frozen experiment configuration disagrees with source")
    path.write_text(json.dumps(spec, indent=2) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_local(folder, part, indices):
    cols = []
    for block, names in BLOCKS.items():
        data_folder = folder / ("v2/cache" if block == "history_context" else "cache")
        names_file = "names.json" if block == "X" else f"{block}_names.json"
        keys = json.loads((data_folder / names_file).read_text())
        data = np.load(data_folder / f"{block}_{part}.npy", mmap_mode="r")
        cols.append(data[np.ix_(indices, [keys.index(k) for k in names])])
    x = np.concatenate(cols, axis=1).astype(np.float64)
    x[:, 1] = np.exp(-np.maximum(x[:, 1], 0) / 36)
    x[:, 2] = np.exp(-np.abs(x[:, 2]))
    x[:, 3:5] = 1 - np.nan_to_num(x[:, 3:5], nan=.5)
    x = np.nan_to_num(x, nan=0., posinf=0., neginf=0.)
    return np.clip(x, -1., 1.)


def listing_features(day, d, ix):
    if day == "0":
        x = np.empty((len(ix), 10))
        for half in (0, 1):
            folder = ROOT / "results_all_days/work" / f"day0_fold{half}"
            local = np.load(folder / "split/test_rows.npy", mmap_mode="r")
            selected = np.flatnonzero(d.fold[ix] == half)
            source_rows = d.rows[ix[selected]]
            pos = np.searchsorted(local, source_rows)
            np.testing.assert_array_equal(local[pos], source_rows)
            x[selected] = read_local(folder, "test", pos)
        return x
    if day == "1":
        folder = ROOT / "all_days/work/day1"
        mapping = np.load(folder / "provenance/test_rows.npy", mmap_mode="r")
        np.testing.assert_array_equal(mapping, d.rows)
        return read_local(folder, "test", ix)
    if day == "2":
        return read_local(ROOT / "fold2", "test", ix)
    if day == "test":
        return read_local(ROOT, "test", ix)
    return read_local(ROOT, "train", d.rows[ix])


@dataclass
class Batch:
    original: np.ndarray
    anchor: np.ndarray
    x: np.ndarray
    starts: np.ndarray
    sizes: np.ndarray
    selected: np.ndarray
    score_floor: np.ndarray
    group: np.ndarray
    item: np.ndarray
    rows: np.ndarray
    labels: np.ndarray | None


def load_day(day, labels=False):
    key = str(day)
    d = load_split(key, labels=labels)
    anchor = .99 * standardize_by_query(d.group, d.incumbent) + .01 * standardize_by_query(d.group, tiny_score(key, d.rows))
    starts = group_starts(d.group)
    full_sizes = np.diff(np.r_[starts, len(anchor)])
    order = np.lexsort((d.item, -anchor, d.group))
    rank = np.empty(len(order), dtype=np.int32)
    rank[order] = np.arange(len(order)) - np.repeat(starts, full_sizes)
    selected = np.flatnonzero(rank < K)
    floor = np.full(len(starts), -np.inf)
    longer = full_sizes > K
    floor[longer] = np.nextafter(anchor[order[starts[longer] + K]], np.inf)
    s = np.minimum(full_sizes, K)
    a = np.r_[0, s.cumsum()[:-1]]
    x = listing_features(key, d, selected)
    means = np.add.reduceat(x, a, axis=0) / s[:, None]
    x -= np.repeat(means, s, axis=0)
    return Batch(d.incumbent, anchor, x, a, s, selected, floor, d.group, d.item, d.rows, d.y)


def fit(days):
    pieces = []
    contributing = 0
    for day in days:
        b = load_day(day, labels=True)
        metric = PreparedNDCG(b.group, b.item, b.labels)
        idcg = metric.ideal
        contributing += int((idcg > 0).sum())
        inside_gain = b.labels[b.selected] / np.repeat(np.maximum(idcg, 1.), b.sizes)
        active = np.add.reduceat(inside_gain, b.starts) > 0
        take = np.repeat(active, b.sizes)
        pieces.append((b.x[take], b.anchor[b.selected[take]], inside_gain[take], b.sizes[active]))
    x, anchor, gain, sizes = (np.concatenate(arrays) for arrays in zip(*pieces))
    starts = np.r_[0, sizes.cumsum()[:-1]]
    masses = np.add.reduceat(gain, starts)
    row_mass = np.repeat(masses, sizes)

    def loss(beta):
        logits = anchor + x @ beta
        peaks = np.maximum.reduceat(logits, starts)
        exps = np.exp(logits - np.repeat(peaks, sizes))
        norms = np.add.reduceat(exps, starts)
        probs = exps / np.repeat(norms, sizes)
        value = (masses @ (peaks + np.log(norms)) - gain @ logits) / contributing
        gradient = x.T @ (row_mass * probs - gain) / contributing
        return float(value + RIDGE * (beta @ beta) / 2), gradient + RIDGE * beta

    opt = minimize(loss, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True,
                   options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 100})
    if not opt.success:
        raise ValueError(opt.message)
    return {"days": days, "eligible": contributing, "top12_with_gain": len(sizes),
            "beta": opt.x.tolist(), "iterations": opt.nit, "loss": float(opt.fun)}


def model(days):
    if not days:
        return None
    path = OUT / ("glm_days_" + "-".join(map(str, days)) + ".json")
    if not path.exists():
        path.write_text(json.dumps(fit(days), indent=2) + "\n")
    return np.asarray(json.loads(path.read_text())["beta"])


def predict(day):
    key = str(day)
    beta = model(TRAIN[key])
    b = load_day(key)
    score = b.anchor.copy()
    if beta is not None:
        score[b.selected] = np.maximum(score[b.selected] + CORRECTION * (b.x @ beta),
                                       np.repeat(b.score_floor, b.sizes))
        # Confirm both shortlist membership and every outside score after applying the strict rank-13 floor.
        order = np.lexsort((b.item, -score, b.group))
        starts = group_starts(b.group)
        full_sizes = np.diff(np.r_[starts, len(score)])
        inside = (np.arange(len(order)) - np.repeat(starts, full_sizes)) < K
        np.testing.assert_array_equal(np.sort(order[inside]), b.selected)
        outside = order[~inside]
        np.testing.assert_array_equal(score[outside], b.anchor[outside])
    suffix = "test" if key == "test" else f"day{day}"
    np.save(OUT / f"pred_{suffix}.npy", score)
    np.save(OUT / f"rows_{suffix}.npy", b.rows)
    return b, score


def evaluate(day):
    b, score = predict(day)
    # Forecast and row IDs are saved before the held-day labels are used for scoring.
    y = np.load(ROOT / "cache/y_train.npy", mmap_mode="r")[b.rows]
    metric = PreparedNDCG(b.group, b.item, y)
    eligible = metric.ideal > 0
    table = pd.DataFrame({"day": day, "query_index": metric.group_ids[eligible],
                          "contacts": np.add.reduceat(y == 3, metric.starts, dtype=np.int32)[eligible],
                          "anchor": metric.per_query(b.anchor)[eligible],
                          "v3": metric.per_query(b.original)[eligible],
                          "candidate": metric.per_query(score)[eligible]})
    ref = json.loads((ROOT / "results_all_days/report.json").read_text())["days"][str(day)]["ndcg"]
    np.testing.assert_allclose([table.anchor.mean(), table.v3.mean()], [ref["blend_1pct"], ref["v3"]],
                               atol=1e-14, rtol=0)
    table.to_csv(OUT / f"queries_day{day}.csv.gz", index=False, float_format="%.17g")
    return summary(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "development", "audit", "test"))
    args = parser.parse_args()
    digest = frozen()
    if args.stage == "freeze":
        print(digest)
        return
    if args.stage == "test":
        predict("test")
    elif args.stage == "development":
        report = {}
        for day in range(4):
            report[day] = evaluate(day)
            print(day, report[day], flush=True)
        (OUT / "development.json").write_text(json.dumps(report, indent=2))
    else:
        if not (OUT / "development.json").exists():
            raise ValueError("Finish the fixed earlier-day runs before the last-day audit")
        last = evaluate(4)
        print(4, last)
        daily = [pd.read_csv(OUT / f"queries_day{d}.csv.gz", float_precision="round_trip") for d in range(5)]
        result = {"recipe_sha256": digest, "days": {str(i): summary(q) for i, q in enumerate(daily)},
                  "pooled_days_0_4": summary(pd.concat(daily, ignore_index=True)),
                  "pooled_days_1_4": summary(pd.concat(daily[1:], ignore_index=True))}
        (OUT / "report.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
