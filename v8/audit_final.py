"""Independently verify one frozen V8 finalist from raw CSV keys, labels and scores."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DAYS = range(5)
DISCOUNTS = 1.0 / np.log2(np.arange(2, 12))


def load(path):
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if arr.ndim != 1:
        raise ValueError(f"Expected a vector at {path}, got {arr.shape}")
    return arr


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def paired(frame):
    delta = (frame.v8 - frame.v3).to_numpy()
    count = len(delta)
    mean = float(delta.mean())
    error = float(delta.std(ddof=1) / np.sqrt(count))
    # Pairs are kept together. The sampling unit is an eligible search.
    rng = np.random.default_rng(952107)
    means = np.empty(4000)
    for i in range(0, len(means), 16):
        selected = rng.integers(count, size=(16, count))
        means[i:i + 16] = delta[selected].mean(axis=1)
    return {"eligible_queries": count, "v3": float(frame.v3.mean()),
            "v8": float(frame.v8.mean()), "v8_minus_v3": mean,
            "ci95_normal": [mean - 1.959963984540054 * error, mean + 1.959963984540054 * error],
            "ci95_percentile_bootstrap": np.quantile(means, [.025, .975]).tolist(),
            "improved": int((delta > 0).sum()), "harmed": int((delta < 0).sum()),
            "unchanged": int((delta == 0).sum())}


def raw_queries(split):
    fields = {"search_id": str, "item_id": str, "target": "uint8", "day": "int8"}
    tail = None
    last = ""
    for block in pd.read_csv(split, chunksize=134000, usecols=fields.keys(), dtype=fields, keep_default_na=False):
        if tail is not None:
            block = pd.concat([tail, block], ignore_index=True)
        last_id = block.search_id.iat[-1]
        tail = block.loc[block.search_id == last_id]
        subset = block.loc[block.search_id != last_id]
        keys = subset.search_id.to_numpy()
        if not len(keys):
            continue
        if keys[0] <= last or (keys[1:] < keys[:-1]).any():
            raise ValueError("Raw searches are not sorted or contiguous")
        boundaries = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(keys)]
        last = keys[-1]
        days, items, y = (subset[col].to_numpy() for col in ("day", "item_id", "target"))
        for a, b in zip(boundaries[:-1], boundaries[1:]):
            yield keys[a], days[a:b], items[a:b], y[a:b]
    if tail is not None:
        if tail.search_id.iat[0] <= last:
            raise ValueError("Raw trailing search is out of order")
        yield tail.search_id.iat[0], *(tail[k].to_numpy() for k in ("day", "item_id", "target"))


def query_scores(y, item, scores):
    y = y.astype(np.int16, copy=False)
    discount = DISCOUNTS[:len(y)]
    ideal = np.dot(np.sort(y)[::-1][:len(discount)], discount)
    result = []
    for score in scores:
        order = np.lexsort((item, -score))[:len(discount)]
        result.append(float(np.dot(y[order], discount) / ideal))
    return result


def run(folder, candidate_queries):
    previous_dir = ROOT / "results_all_days"
    previous = pd.read_csv(previous_dir / "per_query.csv.gz", dtype={"search_id": str},
                           float_precision="round_trip").set_index("search_id", verify_integrity=True)
    d3_keys = previous.loc[previous.day == 3].sort_index().index
    folds = np.empty(len(d3_keys), dtype=np.int8)
    folds[np.random.default_rng(374021).permutation(len(folds))] = np.arange(len(folds)) % 5
    np.testing.assert_array_equal(folds, previous.loc[d3_keys, "query_fold"])
    d3_fold = dict(zip(d3_keys, folds))
    candidates = {d: load(folder / f"day{d}.npy") for d in DAYS}
    old, source_order = {}, {}
    for d in (0, 1):
        base = previous_dir / "input" / f"day{d}"
        idx = load(base / "rows.npy")
        perm = np.argsort(idx)
        source_order[d] = idx[perm]
        old[d] = load(base / "v3.npy")[perm]
    old[2] = load(ROOT / "v3/final_early.npy")
    old[3] = [load(ROOT / f"v3/selection/shortlist/inc_fold{k}.npy") for k in range(5)]
    old[4] = load(ROOT / "v3/final_valid.npy")
    offsets = {d: 0 for d in DAYS}; physical = valid = 0
    rows = []
    for query_idx, (sid, day, item, target) in enumerate(raw_queries(ROOT / "data/train.csv.gz")):
        d = int(day[0]); n = len(item); start = offsets[d]; stop = start + n
        if not (day == d).all() or item[0] == "" or not (item[1:] > item[:-1]).all():
            raise ValueError(f"Inconsistent keys or days for {sid}")
        if not np.isin(target, [0, 1, 3]).all():
            raise ValueError(f"Unexpected target for {sid}")
        if d < 2:
            np.testing.assert_array_equal(source_order[d][start:stop], np.arange(physical, physical + n))
        challenger = candidates[d][start:stop]
        if challenger.shape != (n,) or not np.isfinite(challenger).all():
            raise ValueError(f"Expected a finite V8 score for every item in {sid}")
        if target.any():
            if d == 3:
                before = old[3][d3_fold[sid]][start:stop]
            elif d == 4:
                before = old[4][valid:valid+n]
            else:
                before = old[d][start:stop]
            if before.shape != (n,) or not np.isfinite(before).all():
                raise ValueError(f"Invalid V3 scores for {sid}")
            old_value, new_value = query_scores(target, item, (before, challenger))
            rows.append((sid, query_idx, d, n, old_value, new_value))
        offsets[d] = stop
        physical += n
        if d >= 3:
            valid += n
    for d in DAYS:
        if len(candidates[d]) != offsets[d]:
            raise ValueError(f"V8 day {d} scores have incorrect length")
    for d in range(3):
        assert len(old[d]) == offsets[d]
    assert all(len(s) == offsets[3] for s in old[3]) and len(old[4]) == valid
    frame = pd.DataFrame.from_records(rows, columns=["search_id", "query_index", "day", "n_items", "v3", "v8"])
    frame = frame.set_index("search_id", verify_integrity=True).sort_index()
    def compare(other, scores):
        other = other.sort_index()
        pd.testing.assert_index_equal(frame.index, other.index)
        for key in ["query_index", "day"]:
            np.testing.assert_array_equal(frame[key], other[key])
        errs = {}
        for key in scores:
            np.testing.assert_allclose(frame[key], other[key], rtol=0, atol=2e-15)
            errs[key] = float(np.max(np.abs(frame[key] - other[key])))
        return errs
    old_error = compare(previous, ["v3"])
    np.testing.assert_array_equal(frame.n_items, previous.loc[frame.index].n_items)
    new_error = None
    if candidate_queries:
        other = pd.read_csv(candidate_queries, dtype={"search_id": str}, float_precision="round_trip")
        new_error = compare(other.set_index("search_id", verify_integrity=True), ["v3", "v8"])
    return {"method": "Direct lexical item_id tie breaks and original 0/1/3 gains. Paired 95% normal and 4000 query bootstrap replicates, seed 952107. Pooled means weight eligible searches equally.",
            "v3_archive_max_abs_error": old_error, "v8_report_max_abs_error": new_error,
            "rows_by_day": offsets, "sha256_scores": {d: digest(folder / f"day{d}.npy") for d in DAYS},
            "day4": paired(frame[frame.day == 4]), "all": paired(frame),
            "days1_4": paired(frame[frame.day > 0])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=ROOT / "results_v8/scores")
    parser.add_argument("--query-table", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results_v8/audit.json")
    args = parser.parse_args()
    choice = args.scores.parent / "choice.json"
    locked_hash = digest(choice) if choice.exists() else None
    report = run(args.scores, args.query_table)
    if locked_hash:
        assert digest(choice) == locked_hash
        comparison = args.scores.parent / "comparison.json"
        if comparison.exists() and json.loads(comparison.read_text())["selection_sha256"] != locked_hash:
            raise ValueError("The recipe receipt and score report belong to different runs")
        report["selection_sha256"] = locked_hash
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
