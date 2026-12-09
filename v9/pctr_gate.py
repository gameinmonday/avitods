"""Use original pCTR only where the current ranker has a close race."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, group_starts, paired_delta, standardize_by_query

OUT = ROOT / "results_v9/pctr_gate"
MARKER = OUT / "frozen.json"
TOL = 1e-14


def cached(path):
    return np.load(ROOT / path, mmap_mode="r")


def references(day):
    if day == "test":
        group = cached("cache/g_test.npy")
        item = cached("cache/item_test.npy")
        v3 = cached("v3/final_test.npy")
        tiny = cached("v6/tiny/pred_test.npy")
        pctr = cached("cache/X_test.npy")[:, 0]
        return group, item, None, v3, tiny, pctr, None
    days = cached("cache/day_train.npy")
    rows = np.flatnonzero(days == day)
    group = cached("cache/g_train.npy")[rows]
    item = cached("cache/item_train.npy")[rows]
    y = cached("cache/y_train.npy")[rows]
    pctr = cached("cache/X_train.npy")[rows, 0]
    fold = None
    if day in (0, 1):
        inputs = Path("results_all_days/input") / f"day{day}"
        np.testing.assert_array_equal(rows, cached(inputs/"rows.npy"))
        v3, tiny = (cached(inputs/f"{name}.npy") for name in ("v3", "tiny"))
    elif day == 2:
        v3 = cached("v3/final_early.npy")
        tiny = cached("v6/tiny/pred_early.npy")
    else:
        take = np.flatnonzero(days[cached("cache/valid_mask.npy")] == day)
        tiny = cached("v6/tiny/pred_valid.npy")[take]
        if day == 4:
            v3 = cached("v3/final_valid.npy")[take]
        else:
            from v8.data import load_split
            split = load_split(3)
            np.testing.assert_array_equal(split.rows, rows)
            fold, v3 = split.fold, split.incumbent
    return group, item, y, v3, tiny, pctr, fold


def make_predictors(group, v3, tiny, pctr):
    anchor = 0.99 * standardize_by_query(group, v3) + 0.01 * standardize_by_query(group, tiny)
    # sqrt avoids overreacting to the largest pCTR while preserving its raw ordering.
    pctr_z = standardize_by_query(group, np.sqrt(np.maximum(pctr, 0))).clip(-2, 2)
    starts = group_starts(group)
    sizes = np.diff(np.r_[starts, group.size])
    max_score = np.maximum.reduceat(anchor, starts)
    # Find the runner-up even when it ties the top item. Lexical item positions
    # are already in physical order, so remove only the first top item per list.
    first_top = np.minimum.reduceat(np.where(anchor == np.repeat(max_score, sizes),
                                              np.arange(group.size), group.size), starts)
    runner_up = anchor.copy()
    runner_up[first_top] = -np.inf
    gap = max_score - np.maximum.reduceat(runner_up, starts)
    return anchor, pctr_z, np.repeat(gap, sizes)


def predict(predictors, strength, width):
    anchor, pctr_z, gap = predictors
    weight = strength * np.exp(-gap/width)
    return (1-weight)*anchor + weight*pctr_z


def score_day(day, candidates, reference):
    g, item, y, v3, tiny, pctr, fold = references(day)
    predictors = make_predictors(g, v3, tiny, pctr)
    metric = PreparedNDCG(g, item, y)
    good = metric.ideal > 0
    group_ids = metric.group_ids[good]
    old = metric.per_query(v3)[good]
    anchor = metric.per_query(predictors[0])[good]
    raw = reference.loc[reference.day==day].set_index("query_index").loc[group_ids]
    np.testing.assert_allclose(anchor, raw.blend_1pct, rtol=0, atol=1e-14)
    np.testing.assert_allclose(old, raw.v3, rtol=0, atol=1e-14)
    values = {candidate: metric.per_query(predict(predictors,*candidate))[good] for candidate in candidates}
    folds = fold[metric.starts][good] if fold is not None else None
    return values, old, anchor, folds, group_ids


def measure(values, old, anchor):
    return {"ndcg":float(values.mean()), "v3":float(old.mean()), "blend99":float(anchor.mean()),
            "vs_blend99":paired_delta(values,anchor), "vs_v3":paired_delta(values,old)}


def run():
    # Fixed grid. Primary heuristic is a smooth decay in the lead over the
    # runner-up. Use all eligible queries and verify success in ≥2 early dates.
    baseline = (0., .3)
    candidates = [baseline] + [(s,w) for s in (.02,.05,.10) for w in (.15,.35,.7)]
    ref = pd.read_csv(ROOT/"results_all_days/per_query.csv.gz",
                      usecols=["query_index","day","v3","blend_1pct"])
    history = [score_day(d,candidates,ref) for d in range(3)]
    def early(c):
        return [measure(v[c],old,z) for v,old,z,_,_ in history]
    def delta(m):
        return m["vs_blend99"]["mean"]
    def rank(c):
        m = early(c)
        n = sum(p["vs_blend99"]["n"] for p in m)
        return sum(delta(p)*p["vs_blend99"]["n"] for p in m)/n, sum(delta(p)>TOL for p in m)
    ordered = sorted(candidates, key=lambda c:(-rank(c)[0],c[0],c[1]))
    eligible = [c for c in ordered if rank(c)[0]>TOL and rank(c)[1]>=2]
    finalists = [baseline] + eligible[:1]
    d3 = score_day(3,finalists,ref)
    v, old, z, folds, _ = d3
    finalist = finalists[-1]
    fold_wins = sum(float((v[finalist][folds==fold]-z[folds==fold]).mean())>TOL for fold in np.unique(folds))
    passed = fold_wins>=3 and float((v[finalist]-z).mean())>TOL
    lock = {"candidate":finalist,"day3_gate":bool(passed),"day3_fold_wins":int(fold_wins),
            "grid":[{"candidate":c,"early_delta":rank(c)[0],"early_day_wins":int(rank(c)[1]),
                     "days":early(c)} for c in ordered]}
    OUT.mkdir(parents=True,exist_ok=True)
    MARKER.write_text(json.dumps(lock,ensure_ascii=False,indent=2))
    days = history+[d3,score_day(4,[finalist],ref)]
    rows = [measure(v[finalist],old,anchor) for v,old,anchor,_,_ in days]
    merged = measure(*(np.concatenate(series) for series in zip(*[(v[finalist],o,a) for v,o,a,*_ in days])))
    report = {"frozen_sha256":hashlib.sha256(MARKER.read_bytes()).hexdigest(),"day":rows,"all":merged}
    (OUT/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    pd.concat([pd.DataFrame({"day":day,"query_index":ids,"candidate":v[finalist]})
               for day,(v,_,_,_,ids) in enumerate(days)]).to_csv(OUT/"per_query.csv.gz",index=False,float_format="%.17g")
    print(json.dumps({"frozen":lock["candidate"],"passed_d3":bool(passed),
                      "day_deltas":[delta(r) for r in rows],"all":delta(merged)},indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-output",type=Path)
    args = parser.parse_args()
    if args.test_output:
        group, _, _, v3, tiny, pctr, _ = references("test")
        np.save(args.test_output,predict(make_predictors(group,v3,tiny,pctr),
                                        *json.loads(MARKER.read_text())["candidate"]))
    else:
        run()
