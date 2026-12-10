"""One fixed V12 correction for confirmed markdowns on previously seen listings."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, paired_delta
from v9.history_shift import keys
from v9.pctr_gate import make_predictors, references
from v12.text_margin import predict as v12_predict

OUT = ROOT / "results_v15/history"
RECIPE = {"anchor": "Released V12 text-margin score, with paired 99/1 as additional reference.",
          "signal": "Latest strictly earlier day showing this exact item_id. All prices for that item on that date must agree, be finite and positive; current price must be finite and positive.",
          "observation_cutoffs": "Days 0,1,2 read earlier days only. Both days 3 and 4 freeze the price archive at the end of day 2. Competition test (days 8-12) uses training days 0-4 only; test observations never enter the archive. No action label inputs.",
          "formula": "If 0.50 <= current/previous <= 0.98 add 0.40 * min(log(previous/current),0.30) * 2^(-(day_gap-1)/7). Otherwise add zero. Price rises receive no penalty.",
          "export": "Positive mean vs V12 on day 3, day 4 and all eligible queries, at least three wins over days 1-4, forward (1-4) paired 95% normal CI lower bound >0 and day 4 above 99/1."}


def load(path):
    return np.load(ROOT / path, mmap_mode="r", allow_pickle=False)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def observations(part):
    names = json.loads((ROOT / "cache/names.json").read_text())
    prices = np.ascontiguousarray(load(f"cache/X_{part}.npy")[:, names.index("price")], dtype=np.float64)
    return load(f"cache/day_{part}.npy"), prices, keys(part)


def daily_updates(source, destination, cutoff):
    sday, sprice, skey = source
    dday, dprice, dkey = destination
    if source is destination:
        scodes = dcodes = pd.factorize(skey, sort=False)[0]
    else:
        codes = pd.factorize(np.r_[skey, dkey], sort=False)[0]
        scodes, dcodes = np.split(codes, [len(skey)])
    size = int(max(scodes.max(), dcodes.max()))+1
    last_day = np.full(size, -1, dtype=np.int16)
    last_price = np.full(size, np.nan)
    history_days = iter(sorted(set(sday[sday < cutoff])))
    next_day = next(history_days, None)
    for day in sorted(np.unique(dday)):
        while next_day is not None and next_day < day:
            mask = sday == next_day
            uid, inv = np.unique(scodes[mask], return_inverse=True)
            lo = np.full(len(uid), np.inf); hi = np.full(len(uid), -np.inf)
            np.minimum.at(lo, inv, sprice[mask]); np.maximum.at(hi, inv, sprice[mask])
            good = np.isfinite(lo) & (lo == hi) & (lo > 0)
            last_price[uid] = np.where(good, lo, np.nan)
            last_day[uid] = next_day
            next_day = next(history_days, None)
        idx = np.flatnonzero(dday == day); uid = dcodes[idx]
        previous, current = last_price[uid], dprice[idx]
        gap = day - last_day[uid]
        observable = np.isfinite(previous) & np.isfinite(current) & (current > 0)
        ratio = np.full(len(uid), np.nan)
        np.divide(current, previous, out=ratio, where=observable)
        valid = observable & (ratio <= .98) & (ratio >= .5)
        delta = np.zeros(len(idx))
        delta[valid] = (.4 * np.minimum(-np.log(ratio[valid]), .30)
                        * np.exp2(-(gap[valid].astype(float) - 1.) / 7.))
        if (gap[observable] <= 0).any() or delta.max() > .120000000001:
            raise AssertionError("Noncausal price observation or uncapped score")
        yield int(day), idx, delta, {"impressions": len(idx), "seen_before": int((last_day[uid] >= 0).sum()),
                                     "with_unambiguous_comparable_price": int(observable.sum()),
                                     "candidate_impressions_with_markdown": int(valid.sum()),
                                     "median_bonus_when_applied": float(np.median(delta[valid])) if valid.any() else None}


def scores(part, day, rows, delta):
    group, item, y, v3, tiny, pctr, _ = references(day if part == "train" else "test")
    anchor = make_predictors(group, v3, tiny, pctr)[0]
    phrase = load(f"results_v9/text/phrase_{part}.npy")[rows]
    if part == "test":
        # The test base is scored for the entire CSV, which may contain mixed days.
        baseline = load("results_v12/text_margin/submission/scores.npy") if (ROOT / "results_v12/text_margin/submission/scores.npy").is_file() else None
        if baseline is not None:
            return np.array(baseline[rows], dtype=float, copy=False) + delta
        return v12_predict(group[rows], item[rows], anchor[rows], phrase) + delta
    previous = v12_predict(group, item, anchor, phrase)
    metric = PreparedNDCG(group, item, y)
    ok = metric.ideal > 0
    def ndcg(s):
        return metric.per_query(s)[ok]
    return pd.DataFrame({"day": day, "query_index": metric.group_ids[ok],
                         "fixed01": ndcg(anchor), "v12": ndcg(previous), "candidate": ndcg(previous+delta)})


def summary(frame):
    return {"eligible": len(frame), **{name: float(frame[name].mean()) for name in ("fixed01", "v12", "candidate")},
            **{f"vs_{name}": paired_delta(frame.candidate, frame[name]) for name in ("fixed01", "v12")},
            "up_vs_v12": int((frame.candidate > frame.v12).sum()), "down_vs_v12": int((frame.candidate < frame.v12).sum())}


def evaluate():
    OUT.mkdir(parents=True, exist_ok=True)
    design = OUT/"design.json"
    if design.exists() and json.loads(design.read_text()) != RECIPE:
        raise ValueError("The archived experiment recipe differs")
    write(design, RECIPE)
    train = observations("train")
    frames, details = [], {}
    for d, ix, delta, details_day in daily_updates(train, train, 3):
        details[str(d)] = details_day
        frames.append(scores("train", d, ix, delta))
    frame = pd.concat(frames, ignore_index=True)
    reference = pd.read_csv(ROOT/"results_v12/text_margin/per_query.csv.gz", float_precision="round_trip",
                            usecols=["day", "query_index", "blend99", "candidate"]).set_index(["day", "query_index"], verify_integrity=True)
    aligned = reference.loc[pd.MultiIndex.from_frame(frame[["day", "query_index"]])]
    if len(frame) != len(reference):
        raise ValueError("Incomplete canonical V12 query coverage")
    for new, old in [("fixed01", "blend99"), ("v12", "candidate")]:
        np.testing.assert_allclose(frame[new], aligned[old], atol=2e-15, rtol=0.)
    q = pd.read_csv(ROOT/"results_all_days/per_query.csv.gz", dtype={"search_id": str}, usecols=["day", "query_index", "search_id"])
    frame = frame.merge(q, on=["day", "query_index"], validate="one_to_one", how="inner")
    if len(frame) != len(reference):
        raise ValueError("Incomplete original search-ID coverage")
    assert (frame.loc[frame.day == 0, "candidate"] == frame.loc[frame.day == 0, "v12"]).all()
    days = {str(d): summary(f) for d, f in frame.groupby("day")}
    forward, full = summary(frame[frame.day > 0]), summary(frame)
    passed = (full["vs_v12"]["mean"] > 0 and all(days[str(d)]["vs_v12"]["mean"] > 0 for d in (3, 4))
              and sum(days[str(d)]["vs_v12"]["mean"] > 0 for d in range(1, 5)) >= 3
              and forward["vs_v12"]["ci95"][0] > 0 and days["4"]["vs_fixed01"]["mean"] > 0)
    report = {"design_sha256": hashlib.sha256(design.read_bytes()).hexdigest(), "coverage": details,
              "days": days, "all": full, "forward": forward, "export_passed": bool(passed)}
    frame.to_csv(OUT/"per_query.csv.gz", index=False, float_format="%.17g")
    write(OUT/"report.json", report)
    print(json.dumps({"coverage": [f["candidate_impressions_with_markdown"] for f in details.values()],
                      "daily_vs_v12": [f["vs_v12"]["mean"] for f in days.values()],
                      "all": full, "forward": forward, "day4": days["4"], "export": passed}, indent=2))


def export():
    report = json.loads((OUT/"report.json").read_text())
    if not report["export_passed"] or report["design_sha256"] != hashlib.sha256((OUT/"design.json").read_bytes()).hexdigest():
        raise ValueError("Independent export criterion failed")
    test = observations("test")
    s = np.empty(len(test[0]))
    for day, rows, delta, _ in daily_updates(observations("train"), test, 5):
        s[rows] = scores("test", day, rows, delta)
    assert np.isfinite(s).all()
    np.save(OUT/"pred_test.npy", s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["backtest", "export"])
    {"backtest": evaluate, "export": export}[parser.parse_args().stage]()
