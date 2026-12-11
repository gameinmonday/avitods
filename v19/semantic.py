"""Verify one automotive fitment exchange over V15. All labels enter evaluation only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, group_starts, paired_delta
from v15.metric_boundary import Boundary
from v19.semantic_fitment import evidence, request

OUT = ROOT / "results_v19/semantic"
METRIC = ROOT / "results_v15/metric"
SPEC = {
    "anchor": "Released V15 metric cutoff decisions, cap from the frozen V15 choice.json.",
    "feature": "Category 10 only. Detect one named vehicle or one explicit make plus component. Resolve Russian and Latin aliases, chassis codes and generations. Exact vehicle fitment must match a requested component if recognizable. Explicit different model, make or stated generation is negative evidence; unknown stays neutral. Wheel/tire queries excluded.",
    "exchange": "One pair per query. Upper candidate has explicit conflicting fitment. Lower has corroborated fitment. Consider upper ranks 1–10 and lower up to 3 positions below. Maximum V15 score gap 0.40. First eligible upper then nearest eligible lower. Skip score ties at either endpoint.",
    "validation": "Single preset on all historical splits, no training or retrospective grid. Require pooled early lift and two early day wins, then D3 lift and three of five positive query folds. D4 is a final descriptive audit.",
}


def save(name, value):
    dest = OUT/name
    temp = dest.with_suffix(".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    temp.replace(dest)


def freeze():
    OUT.mkdir(exist_ok=True, parents=True)
    spec = {**SPEC, "code_sha256": {f: hashlib.sha256((Path(__file__).parent/f).read_bytes()).hexdigest()
                                   for f in ("semantic.py", "semantic_fitment.py")}}
    path = OUT/"choice.json"
    if path.exists() and json.loads(path.read_text()) != spec:
        raise ValueError("Frozen experiment recipe mismatch")
    if not path.exists():
        save("choice.json", spec)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def profile(which):
    dest = OUT/f"evidence_{which}.npy"
    if dest.exists():
        return np.load(dest, mmap_mode="r")
    groups = np.load(ROOT/f"cache/g_{which}.npy", mmap_mode="r")
    out = np.zeros(len(groups), dtype=np.int8)
    offset = 0
    for frame in pd.read_csv(ROOT/f"data/{which}.csv.gz", usecols=["query", "title", "category"],
                             dtype={"query":str, "title":str}, keep_default_na=False, chunksize=120000):
        codes, queries = pd.factorize(frame["query"], sort=False)
        requests = [request(q) for q in queries]
        active = (frame.category.to_numpy() == 10) & np.asarray([q is not None for q in requests])[codes]
        titles = frame.title.to_numpy()
        idx = np.flatnonzero(active)
        out[offset+idx] = [evidence(requests[codes[i]], titles[i]) for i in idx]
        offset += len(frame)
    if len(out) != offset:
        raise ValueError(f"{which} raw file disagrees with cache row count")
    partial = OUT/f"evidence_{which}.partial.npy"
    np.save(partial, out)
    partial.replace(dest)
    return out


def exchange(group, item, anchor, flags):
    order = np.lexsort((item, -anchor, group))
    starts = group_starts(group)
    sizes = np.diff(np.r_[starts, len(group)])
    best = np.zeros(len(starts), dtype=bool)
    answer = anchor.copy()
    tied = np.zeros(len(group), dtype=bool)
    adjacent = (group[order[1:]] == group[order[:-1]]) & (anchor[order[1:]] == anchor[order[:-1]])
    tied[:-1] |= adjacent
    tied[1:] |= adjacent
    for upper_rank in range(10):
        for distance in (1, 2, 3):
            eligible = np.flatnonzero(~best & (sizes > upper_rank+distance))
            u = starts[eligible]+upper_rank
            l = u+distance
            upper, lower = order[u], order[l]
            take = (~tied[u] & ~tied[l] & (flags[upper] < 0) & (flags[lower] > 0) &
                    (anchor[upper]-anchor[lower] <= .40))
            best[eligible[take]] = True
            upper, lower = upper[take], lower[take]
            answer[upper], answer[lower] = anchor[lower], anchor[upper]
    return answer, best


def summary(frame):
    return {"n": len(frame), "v15": float(frame.v15.mean()), "candidate": float(frame.candidate.mean()),
            "vs_v15": paired_delta(frame.candidate, frame.v15), "exchanged_queries": int(frame.exchanged.sum()),
            "wins": int((frame.candidate > frame.v15+1e-14).sum()),
            "losses": int((frame.candidate < frame.v15-1e-14).sum())}


def score_day(day, raw_flags, v15_by_query):
    x = Boundary(day, labels=True)
    d = x.d
    prior, _ = x.predict(json.loads((METRIC/"choice.json").read_text())["cap"])
    candidate, changed = exchange(d.group, d.item, prior, raw_flags[d.rows])
    m = PreparedNDCG(d.group, d.item, d.y)
    active = m.ideal > 0
    frame = pd.DataFrame({"query_index": m.group_ids[active], "day": day, "fold": d.fold[m.starts][active],
                          "v15": m.per_query(prior)[active], "candidate": m.per_query(candidate)[active],
                          "exchanged": changed[active]})
    ref = v15_by_query[v15_by_query.day == day].set_index("query_index").loc[frame.query_index]
    np.testing.assert_allclose(frame.v15, ref.candidate, atol=2e-15, rtol=0)
    if ((np.abs(frame.candidate-frame.v15) > 1e-14) & ~frame.exchanged).any():
        raise ValueError("A query changed outside selected exchanges")
    return frame


def shifted(frame):
    odds = pd.read_csv(ROOT/"results_v11/shift/oof_query_odds.csv.gz", usecols=["day","search_id","pooled_odds"],
                       dtype={"search_id": str}, float_precision="round_trip")
    ids = pd.read_csv(ROOT/"results_all_days/per_query.csv.gz", usecols=["day","query_index","search_id"],
                      dtype={"search_id": str})
    weighted = frame.merge(ids, on=["day","query_index"], validate="one_to_one").merge(
        odds, on=["day","search_id"], validate="one_to_one")
    if len(weighted) != len(frame) or not np.isfinite(weighted.pooled_odds).all():
        raise ValueError("Archived shift odds incomplete")
    clips = json.loads((ROOT/"results_v11/shift/report.json").read_text())["method"]["clips"]
    result = {}
    for region, d in (("all", weighted), ("d3_4", weighted[weighted.day>=3])):
        results = {}
        for name, bounds in clips.items():
            w = np.clip(d.pooled_odds.to_numpy(), *bounds)
            delta = (d.candidate-d.v15).to_numpy()
            point = float(np.average(delta, weights=w))
            se = np.sqrt(len(w)/(len(w)-1)*np.sum((w*(delta-point))**2))/w.sum()
            results[name] = {"n":len(d), "ess":float(w.sum()**2/np.square(w).sum()), "delta":point,
                             "ci95":[point-1.96*se, point+1.96*se],
                             "v15":float(np.average(d.v15,weights=w)),
                             "candidate":float(np.average(d.candidate,weights=w))}
        result[region] = results
    return result


def evaluate():
    digest = freeze()
    f = profile("train")
    ref = pd.read_csv(METRIC/"per_query.csv.gz", usecols=["day","query_index","candidate"], float_precision="round_trip")
    frames = [score_day(i, f, ref) for i in range(3)]
    early = summary(pd.concat(frames))
    early_ok = (early["vs_v15"]["mean"] > 0 and
                sum(summary(x)["vs_v15"]["mean"] > 0 for x in frames) >= 2)
    save("early.json", {"choice_sha":digest, "passed":early_ok, "summary":early})
    d3 = score_day(3, f, ref)
    by_fold = {str(k): summary(g) for k,g in d3.groupby("fold")}
    if len(by_fold) != 5:
        raise ValueError("Expected five D3 folds")
    d3_wins = sum(x["vs_v15"]["mean"] > 0 for x in by_fold.values())
    d3_ok = bool(early_ok and summary(d3)["vs_v15"]["mean"] > 0 and d3_wins>=3)
    save("confirmation.json", {"choice_sha":digest, "passed":d3_ok, "folds":by_fold, "positive_folds":d3_wins})
    frames.extend([d3, score_day(4, f, ref)])
    pooled = pd.concat(frames, ignore_index=True)
    pooled.to_csv(OUT/"per_query.csv.gz", index=False, float_format="%.17g")
    doc = {"choice_sha":digest, "early":early, "early_ok":early_ok, "d3_ok":d3_ok,
           "positive_d3_folds":d3_wins, "days":{str(i):summary(g) for i,g in enumerate(frames)},
           "pooled":summary(pooled), "d1_4":summary(pooled[pooled.day>0]), "shift":shifted(pooled)}
    save("report.json", doc)
    print(doc["pooled"], "D3 gate",d3_ok, "primary shift",doc["shift"]["all"]["primary"], flush=True)


def score_test():
    freeze()
    flags = profile("test")
    group = np.load(ROOT/"cache/g_test.npy", mmap_mode="r")
    item = np.load(ROOT/"cache/item_test.npy", mmap_mode="r")
    anchor = np.load(METRIC/"scores_test.npy", mmap_mode="r")
    score, selected = exchange(group, item, anchor, flags)
    if not (len(score)==len(flags)==len(group) and np.isfinite(score).all()):
        raise ValueError("Bad test scores")
    np.save(OUT/"pred_test.npy", score)
    save("test.json", {"pairs":len(score), "queries":len(selected), "exchanges":int(selected.sum())})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "evaluate", "test"))
    stage = cli.parse_args().stage
    if stage == "freeze":
        print(freeze(), flush=True)
    elif stage == "evaluate":
        evaluate()
    else:
        score_test()
