"""Check V8 split provenance and the released V3 formula; never request day-4 labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data import BASE, load_split


def standardize(values):
    z = values.astype(np.float64, copy=True)
    z -= z[0]
    z -= z.mean()
    scale = np.sqrt(np.mean(z * z))
    if scale > 0:
        z /= scale
    return z


def run(root, frozen=None):
    if frozen:
        recipe = json.loads(frozen.read_text())["recipe"]
        op = recipe["operation"]
        if op["kind"] != "transfer":
            raise ValueError("The finalist audit currently covers the selected weight-transfer recipe")

    archive = root / "results_all_days/per_query.csv.gz"
    prior = pd.read_csv(archive, usecols=["day", "search_id", "query_index", "query_fold", "n_items"],
                        dtype={"search_id": str}).set_index("query_index", verify_integrity=True)
    result = {}
    sampled = []
    rng = np.random.default_rng(128964)
    for day in range(5):
        data = load_split(day, root=root, labels=False)
        starts = np.r_[0, np.flatnonzero(data.group[1:] != data.group[:-1])+1]
        stop = np.r_[starts[1:], len(data.group)]
        test = np.sort(rng.choice(len(starts), 100, replace=False))
        error_base = error_final = error_candidate = 0.
        if frozen:
            candidate = np.load(frozen.parent / "scores" / f"day{day}.npy", mmap_mode="r")
        for k in test:
            index = slice(starts[k], stop[k])
            group = int(data.group[starts[k]])
            config = int(data.config[starts[k]])
            assert (data.config[index] == config).all()
            assert (data.fold[index] == data.fold[starts[k]]).all()
            raw = data.raw[index]
            z = np.stack([standardize(raw[:, j]) for j in range(8)], axis=1)
            baseline = np.zeros(len(raw))
            for i in sorted(range(7), key=BASE.__getitem__):
                baseline += data.v2_weights[config, i] * z[:, i]
            a = data.share[config]
            final = (1 - a) * standardize(baseline) + a * z[:, -1]
            base_diff = np.max(np.abs(baseline - data.baseline[index]))
            final_diff = np.max(np.abs(final - data.incumbent[index]))
            error_base = max(float(base_diff), error_base)
            error_final = max(float(final_diff), error_final)
            if frozen:
                before = data.v2_weights[config].copy()
                before[BASE.index(op["source"])] -= op["amount"]
                before[BASE.index(op["dest"])] += op["amount"]
                mix = z[:, :7] @ before
                share = np.clip(a + (recipe["hard16_share"] - .20), 0, 1)
                pred = (1-share) * standardize(mix) + share * z[:, -1]
                error_candidate = max(float(np.max(np.abs(pred-candidate[index]))), error_candidate)
            if group in prior.index:
                row = prior.loc[group]
                assert row.day == day and row.n_items == len(raw)
                if day in (0, 3):
                    assert row.query_fold == data.fold[starts[k]]
            assert np.all(np.diff(data.rows[index]) == 1)
            assert np.array_equal(data.item[index], np.arange(len(raw)))
            sampled.append((int(data.rows[starts[k]]), int(data.rows[stop[k]-1]), group, day))
        if max(error_base, error_final, error_candidate) >= 1e-12:
            raise AssertionError(f"Reconstructed scores differ for day {day}")
        result[str(day)] = {"sampled_complete_searches": len(test), "max_abs_baseline": error_base,
                            "max_abs_v3": error_final}
        if frozen:
            result[str(day)]["max_abs_candidate"] = error_candidate
    # Stream keys/days only, validating the sampled raw-row ranges and complete
    # query boundaries against the physical CSV, including neighbouring rows.
    raw_ids = set()
    for first, last, _, _ in sampled:
        raw_ids.update(range(max(0, first - 1), last + 2))
    required = np.array(sorted(raw_ids)); found = {}; offset = 0
    for part in pd.read_csv(root / "data/train.csv.gz", dtype={"search_id": str, "item_id": str, "day": "int8"},
                            usecols=["search_id", "item_id", "day"], keep_default_na=False, chunksize=180000):
        lo, hi = np.searchsorted(required, [offset, offset + len(part)])
        positions = required[lo:hi]
        rows = part.iloc[positions - offset]
        found.update(zip(positions, zip(rows.search_id, rows.item_id, rows.day)))
        offset += len(part)
    for first, last, group, day in sampled:
        rows = [found[i] for i in range(first, last+1)]
        sid = rows[0][0]
        assert all(x[0] == sid and x[2] == day for x in rows)
        items = [x[1] for x in rows]
        assert items == sorted(set(items))
        if first:
            assert found[first-1][0] != sid
        if last+1 < offset:
            assert found[last+1][0] != sid
        if group in prior.index:
            assert sid == prior.at[group, "search_id"]
    return {"seed": 128964, "labels_loaded": False, "candidate_scores_loaded": bool(frozen),
            "raw_train_rows": offset, "checks": result}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    cli.add_argument("--output", type=Path)
    cli.add_argument("--verify-locked-recipe", type=Path, help="Optional locked choice.json next to completed scores/")
    args = cli.parse_args()
    result = run(args.root, args.verify_locked_recipe)
    out = args.output or args.root / "results_v8" / ("audit_recipe.json" if args.verify_locked_recipe else "audit_split.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
