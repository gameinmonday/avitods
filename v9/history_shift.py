"""One fixed, target-free, temporal exact-listing pCTR surprise experiment."""
import argparse
import gc
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, paired_delta, standardize_by_query
from v8.data import load_split

OUT = ROOT / "results_v9/history"
SCALE = .05
HALF_LIFE = 3.
SPEC = {"name": "rank_percentile_innovation", "scale": SCALE, "half_life_days": HALF_LIFE,
        "state": "Exact item ID, prior days only, pCTR rank percentile mean and variance with exponential age weights. Day 3 and day 4 both freeze the history after day 2. Test reads training days 0-4 only.",
        "prior": "Day 0 rank moments, pooled within-listing variance from day-0 repeats. Count prior = within/between variance clipped to [1,20].",
        "correction": "0.05 * effective_count/(effective_count+prior_count) * clip((current percentile - shrunken mean)/shrunken standard deviation, -2, 2)",
        "leader": "0.99 * within-query z(V3) + 0.01 * within-query z(tiny). No correction for unseen listings.",
        "test_export": "Only if both day 4 and pooled days 0-4 exceed the 1% tiny blend."}


def load(p):
    return np.load(p, mmap_mode="r", allow_pickle=False)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def keys(part):
    # The V3 identity cache stores the same label-free hashes in physical source order.
    existing = ROOT / f"v3/empirical/keys/items_{part}.npy"
    if existing.exists():
        return load(existing)
    frames = pd.read_csv(ROOT / f"data/{part}.csv.gz", usecols=["item_id"], dtype=str,
                         keep_default_na=False, chunksize=120000)
    return np.concatenate([pd.util.hash_pandas_object(frame.item_id, index=False).to_numpy() for frame in frames])


def source(part):
    names = json.loads((ROOT / "cache/names.json").read_text())
    return (load(ROOT / f"cache/day_{part}.npy"),
            np.array(load(ROOT / f"cache/X_{part}.npy")[:, names.index("pctr_pct")], dtype=np.float64),
            keys(part))


def prior(rank, key):
    codes = pd.factorize(key, sort=False)[0]
    count = np.bincount(codes)
    means = np.bincount(codes, weights=rank) / count
    residual = rank - means[codes]
    dof = len(rank) - len(count)
    within = float(np.dot(residual, residual) / dof)
    variance = float(rank.var())
    between = max(variance - within, 1e-8)
    return {"mean": float(rank.mean()), "variance": variance, "within_item_variance": within,
            "between_item_variance": between, "prior_count": float(np.clip(within/between, 1., 20.)),
            "source_rows_day0": len(rank), "source_distinct_items": len(count), "within_degrees_of_freedom": dof}


def corrections(history, current, destination, calibration):
    hist_days, hist_rank, hist_key = history
    dates, rank, key = current
    # The lookup uses integer codes for observed listing identities only; factorizing
    # destination keys affects addressing only. It contributes no exposure or rank data.
    if history is current:
        hist_ids = ids = pd.factorize(hist_key, sort=False)[0]
    else:
        codes = pd.factorize(np.r_[hist_key, key], sort=False)[0]
        hist_ids, ids = codes[:len(hist_key)], codes[len(hist_key):]
    size = int(max(hist_ids.max(), ids.max())) + 1
    p = calibration["prior_count"]
    mean0 = calibration["mean"]
    second0 = calibration["variance"] + mean0 ** 2
    for day in sorted(np.unique(dates)):
        rows = np.flatnonzero(dates == day)
        until = int(min(day, 3) if destination == "backtest" else min(day, 5))
        take = hist_days < until
        weights = np.exp2(-(day - hist_days[take].astype(np.float64)) / HALF_LIFE)
        lookup = ids[rows]; observed = hist_ids[take]; values = hist_rank[take]
        def accumulate(w):
            return np.bincount(observed, weights=w, minlength=size)[lookup]
        count = accumulate(weights)
        mean = (accumulate(weights * values) + p * mean0) / (count + p)
        second = (accumulate(weights * values ** 2) + p * second0) / (count + p)
        sd = np.sqrt(np.maximum(second - mean ** 2, 1e-8))
        reliability = count / (count + p)
        update = SCALE * reliability * np.clip((rank[rows] - mean) / sd, -2., 2.)
        yield int(day), rows, update, {"history_source_days": np.unique(hist_days[take]).tolist(),
                                      "rows": len(rows), "seen_rows": int((count > 0).sum()),
                                      "seen_fraction": float((count > 0).mean()), "mean_reliability": float(reliability.mean()),
                                      "correction_rms_all_rows": float(np.sqrt(np.mean(update ** 2)))}


def tiny(split, day):
    if day == "test":
        return load(ROOT / "v6/tiny/pred_test.npy")
    if day in (0, 1):
        folder = ROOT / "results_all_days/input" / f"day{day}"
        idx = load(folder / "rows.npy")
        order = np.argsort(idx)
        np.testing.assert_array_equal(idx[order], split.rows)
        return load(folder / "tiny.npy")[order]
    if day == 2:
        return load(ROOT / "v6/tiny/pred_early.npy")
    idx = np.flatnonzero(load(ROOT / "cache/valid_mask.npy"))
    j = np.searchsorted(idx, split.rows)
    np.testing.assert_array_equal(idx[j], split.rows)
    return load(ROOT / "v6/tiny/pred_valid.npy")[j]


def leader(split, day):
    return .99 * standardize_by_query(split.group, split.incumbent) + .01 * standardize_by_query(split.group, tiny(split, day))


def compare(frame):
    return {"eligible": len(frame), **{m: float(frame[m].mean()) for m in ("v3", "leader", "candidate")},
            **{f"minus_{m}": paired_delta(frame.candidate, frame[m]) for m in ("v3", "leader")},
            "up_vs_leader": int((frame.candidate > frame.leader).sum()),
            "down_vs_leader": int((frame.candidate < frame.leader).sum())}


def backtest():
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "design.json", SPEC)
    history = source("train")
    first = history[0] == 0
    calibration = prior(history[1][first], history[2][first])
    reference = pd.read_csv(ROOT / "results_all_days/per_query.csv.gz", dtype={"search_id": str},
                            usecols=["query_index", "search_id", "day", "v3", "blend_1pct"],
                            float_precision="round_trip").set_index("query_index", verify_integrity=True)
    daily = {}; coverage = {}; tables = []
    for day, rows, correction, stats in corrections(history, history, "backtest", calibration):
        coverage[str(day)] = stats
        split = load_split(day, labels=True)
        np.testing.assert_array_equal(rows, split.rows)
        metric = PreparedNDCG(split.group, split.item, split.y)
        use = metric.ideal > 0
        baseline = leader(split, day)
        group_ids = metric.group_ids[use]
        previous = reference.loc[group_ids]
        np.testing.assert_array_equal(previous.day, np.full(len(previous), day))
        before = metric.per_query(split.incumbent)[use]
        blend = metric.per_query(baseline)[use]
        np.testing.assert_allclose(previous.v3, before, atol=2e-15, rtol=0)
        np.testing.assert_allclose(previous.blend_1pct, blend, atol=2e-15, rtol=0)
        frame = pd.DataFrame({"search_id": previous.search_id.to_numpy(), "query_index": group_ids, "day": day,
                              "v3": before, "leader": blend, "candidate": metric.per_query(baseline + correction)[use]})
        daily[str(day)] = compare(frame); tables.append(frame)
        del split, metric, frame, correction; gc.collect()
    all_rows = pd.concat(tables, ignore_index=True)
    np.testing.assert_array_equal(sorted(all_rows.search_id), sorted(reference.search_id))
    summary = {"design": SPEC, "calibration": calibration, "coverage": coverage, "days": daily,
               "all": compare(all_rows), "days1_4": compare(all_rows[all_rows.day > 0])}
    summary["test_allowed"] = (daily["4"]["minus_leader"]["mean"] > 0 and summary["all"]["minus_leader"]["mean"] > 0)
    write_json(OUT / "evaluation.json", summary)
    all_rows.to_csv(OUT / "per_query.csv.gz", index=False, float_format="%.17g")
    print(json.dumps({key: value["minus_leader"]["mean"] for key, value in daily.items()}))
    print(json.dumps(summary["all"]), flush=True)


def export():
    report = json.loads((OUT / "evaluation.json").read_text())
    if not report["test_allowed"]:
        raise ValueError("Fixed experiment did not satisfy the announced export criterion")
    train, test = source("train"), source("test")
    split = load_split("test")
    scores = leader(split, "test")
    for _, rows, update, _ in corrections(train, test, "test", report["calibration"]):
        scores[rows] += update
    assert np.isfinite(scores).all()
    np.save(OUT / "pred_test.npy", scores)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["backtest", "export"])
    if cli.parse_args().stage == "backtest":
        backtest()
    else:
        export()
