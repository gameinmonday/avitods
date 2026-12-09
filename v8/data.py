"""Aligned out-of-sample component scores and exact reconstruction of the released V3 stack."""
from dataclasses import dataclass
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, group_starts, standardize_by_query

COMPONENTS = ("old_lightgbm", "old_neural", "deepsets", "pctr_teacher", "sparse",
              "vechistory", "veclambda", "hard16")
BASE = COMPONENTS[:-1]


def array(path):
    return np.load(path, mmap_mode="r")


def metadata(path):
    return json.loads(path.read_text())


@dataclass
class Split:
    name: str
    root: Path
    raw: np.ndarray
    z: np.ndarray
    rows: np.ndarray
    group: np.ndarray
    item: np.ndarray
    y: np.ndarray | None
    fold: np.ndarray
    config: np.ndarray
    v2_weights: np.ndarray
    share: np.ndarray
    baseline: np.ndarray
    incumbent: np.ndarray

    def keys(self):
        """Exact original search_id and item_id, reading only ID columns and preserving leading zeros."""
        source = "test" if self.name == "test" else "train"
        path = self.root / "data" / f"{source}.csv.gz"
        pieces = []
        offset = 0
        for frame in pd.read_csv(path, usecols=["search_id", "item_id"], dtype=str,
                                 keep_default_na=False, chunksize=120000):
            lo, hi = np.searchsorted(self.rows, [offset, offset + len(frame)])
            if hi > lo:
                pieces.append(frame.iloc[self.rows[lo:hi] - offset])
            offset += len(frame)
            if hi == len(self.rows):
                break
        keys = pd.concat(pieces, ignore_index=True)
        if len(keys) != len(self.rows) or keys.duplicated().any():
            raise ValueError(f"{self.name}: duplicate or missing source pair")
        return keys

    def reconstruct(self, weights=None, share=None):
        """Return the V2 and V3 scores, optionally replacing the seven weights and hard16 share.

        A (7,) vector or scalar share broadcasts across folds. A two-dimensional
        weight matrix or share vector follows this split's config IDs.
        """
        weights = self.v2_weights if weights is None else np.asarray(weights, dtype=float)
        share = self.share if share is None else np.atleast_1d(np.asarray(share, dtype=float))
        count = len(self.v2_weights)
        weights = np.broadcast_to(weights, (count, len(BASE)))
        share = np.broadcast_to(share, (count,))
        if not np.all(np.isfinite(weights)) or not np.all(np.isfinite(share)):
            raise ValueError("Nonfinite stack coefficient")
        baseline = np.zeros(len(self.rows), dtype=np.float64)
        # Match v2.ensemble.blend's sorted summation order, including floating-point tie handling.
        for name in sorted(BASE):
            j = BASE.index(name)
            baseline += self.z[:, j] * weights[self.config, j]
        alpha = share[self.config]
        combined = (1 - alpha) * standardize_by_query(self.group, baseline) + alpha * self.z[:, -1]
        # At endpoints, v3.common.mixture returns the original score verbatim.
        combined[alpha == 0] = baseline[alpha == 0]
        combined[alpha == 1] = self.raw[alpha == 1, -1]
        return baseline, combined


def _d3_folds(root, group):
    # Official V3 gate assigned folds to the eligible searches only. The saved
    # audit identifies those exact searches without opening any target column.
    official = pd.read_csv(root / "v3/selection/shortlist/day3_oof.csv.gz",
                           usecols=["query_index", "fold"])
    starts = group_starts(group)
    query_ids = group[starts]
    positions = np.searchsorted(query_ids, official.query_index)
    if not np.array_equal(query_ids[positions], official.query_index) or official.query_index.duplicated().any():
        raise ValueError("Day-3 audit keys are not unique matching query IDs")
    # Deterministic independent groups for complete prediction coverage on zero-IDCG searches.
    fold = ((pd.util.hash_array(query_ids.astype(np.int64)) % 5).astype(np.int8))
    fold[positions] = official.fold.to_numpy(dtype=np.int8)
    return np.repeat(fold, np.diff(np.r_[starts, len(group)]))


def _read_sources(folder, entries, stage, index, n):
    raw = np.empty((n, len(COMPONENTS)), dtype=np.float64)
    for j, name in enumerate(BASE):
        raw[:, j] = array(folder / entries[name][stage])[index]
    return raw


def _fixed(folder, entries, stage, index, n, suffix):
    raw = _read_sources(folder, entries, stage, index, n)
    v3 = folder / "v3"
    raw[:, -1] = array(v3 / "shortlist" / f"family_{suffix}.npy")[index]
    baseline = array(v3 / f"baseline_{suffix}.npy")[index]
    incumbent = array(v3 / f"final_{suffix}.npy")[index]
    return raw, baseline, incumbent


def _local_folder(root, day, half=0):
    if day == 0:
        return root / "results_all_days/work" / f"day0_fold{half}", "split"
    return root / "all_days/work/day1", "provenance"


def _local_components(root, entries, day, rows, group, item, halves):
    raw = np.empty((len(rows), len(COMPONENTS)), dtype=np.float64)
    baseline = np.empty(len(rows))
    incumbent = np.empty(len(rows))
    fold = np.full(len(rows), -1, dtype=np.int8)
    for half in halves:
        folder, mapping = _local_folder(root, day, half)
        keys = array(folder / mapping / "test_rows.npy")
        idx = np.searchsorted(rows, keys)
        if not np.array_equal(rows[idx], keys) or np.any(fold[idx] != -1):
            raise ValueError("Local holdout is not a disjoint subset of the requested day")
        if not np.array_equal(item[idx], array(folder / "cache/item_test.npy")):
            raise ValueError("Local holdout's lexical item positions disagree with source")
        if not np.array_equal(group_starts(group[idx]), group_starts(array(folder / "cache/g_test.npy"))):
            raise ValueError("Local holdout's query boundaries disagree with source")
        raw[idx], baseline[idx], incumbent[idx] = _fixed(folder, entries, "test", slice(None), len(idx), "test")
        fold[idx] = half
    if np.any(fold < 0):
        raise ValueError("Local holdouts do not cover the requested rows")
    return raw, baseline, incumbent, fold


def load_split(split, *, labels=False, root=ROOT):
    """Load day 0–4, test or day0_fold0/day0_fold1. A split always contains whole queries.

    rows is a zero-based raw train.csv.gz index, except on test where it indexes
    test.csv.gz. group is the global integer search ID in that source and item
    is the exact within-search lexicographic item-ID rank. Use keys() for strings.
    """
    root = Path(root)
    name = str(split).lower().replace("-", "_")
    choice = metadata(root / "v2/frozen/choice.json")
    records = choice["manifest"]
    entries = {e["name"]: e for e in records["anchor"] + records["candidates"]}
    # The frozen release carries these recipes under reference/ even when no
    # historical validation scores or fold workspaces are installed.
    gate = metadata(root / "v3/reference/selection/shortlist/assessment.json")
    chosen = metadata(root / "v3/reference/shortlist/family_choice.json")
    if any(entry["variant"] != "hard16" for entry in chosen):
        raise ValueError("Expected hard16 in every released shortlist configuration")
    is_test = name == "test"
    if is_test:
        if labels:
            raise ValueError("The competition test has no targets")
        day, half = None, None
        rows = np.arange(len(array(root / "cache/g_test.npy")))
    else:
        half = {"day0_fold0": 0, "day0_fold1": 1}.get(name)
        day = 0 if half is not None else int(name.removeprefix("day"))
        if day not in range(5):
            raise ValueError("Expected a training day 0–4 or test")
        if half is None:
            rows = np.flatnonzero(array(root / "cache/day_train.npy") == day)
        else:
            local, mapping = _local_folder(root, 0, half)
            rows = array(local / mapping / "test_rows.npy")
    part = "test" if is_test else "train"
    group = array(root / "cache" / f"g_{part}.npy")[rows]
    item = array(root / "cache" / f"item_{part}.npy")[rows]
    starts = group_starts(group)
    if np.any(np.diff(group[starts]) <= 0) or not np.all(item[starts] == 0):
        raise ValueError("Expected contiguous whole searches in source order")
    y = array(root / "cache/y_train.npy")[rows] if labels else None
    n = len(rows)
    fold = np.full(n, -1, dtype=np.int8)
    config = np.zeros(n, dtype=np.int8)
    mixes = [choice["weights"]]
    shares = [gate["full_day3_share"]]
    if day in (0, 1):
        halves = [half] if half is not None else ([0, 1] if day == 0 else [0])
        raw, baseline, incumbent, local_fold = _local_components(root, entries, day, rows, group, item, halves)
        if day == 0:
            fold = local_fold
    elif day in (3, 4):
        valid_rows = np.flatnonzero(array(root / "cache/valid_mask.npy"))
        vi = np.searchsorted(valid_rows, rows)
        if not np.array_equal(valid_rows[vi], rows):
            raise ValueError("Validation prediction row mapping failed")
        if day == 4:
            raw, baseline, incumbent = _fixed(root, entries, "valid", vi, n, "valid")
        else:
            fold = config = _d3_folds(root, group)
            raw = _read_sources(root, entries, "valid", vi, n)
            baseline, incumbent = np.empty(n), np.empty(n)
            v3 = root / "v3"
            for f in range(5):
                take = fold == f
                raw[take, -1] = array(v3 / "shortlist" / f"family_fold{f}.npy")[take]
                baseline[take] = array(v3 / "selection" / f"baseline_fold{f}.npy")[take]
                incumbent[take] = array(v3 / "selection/shortlist" / f"inc_fold{f}.npy")[take]
            mixes = [entry["weights"] for entry in sorted(choice["stack"]["folds"], key=lambda e: e["fold"])]
            shares = [entry["share"] for entry in sorted(gate["folds"], key=lambda e: e["fold"])]
    else:
        stage = "test" if is_test else "early"
        if day == 2:
            if not np.array_equal(group_starts(array(root / "fold2/cache/g_test.npy")), starts):
                raise ValueError("Day-2 holdout's query boundaries disagree with raw data")
            if not np.array_equal(array(root / "fold2/cache/item_test.npy"), item):
                raise ValueError("Day-2 holdout's lexical item positions disagree with raw data")
        raw, baseline, incumbent = _fixed(root, entries, stage, slice(None), n, stage)
    if not np.isfinite(raw).all() or not np.isfinite(baseline).all() or not np.isfinite(incumbent).all():
        raise ValueError("Expected finite scores from every component on every candidate")
    z = np.column_stack([standardize_by_query(group, raw[:, j]) for j in range(len(COMPONENTS))])
    weights = np.asarray([[w[name] for name in BASE] for w in mixes])
    return Split(name, root, raw, z, rows, group, item, y, fold, config, weights, np.asarray(shares),
                 baseline, incumbent)


load_day = load_split


def verify(split):
    # The day-4 label column remains unopened. Score equality suffices to prove rank equality.
    key = str(split).lower().removeprefix("day")
    labels = key not in ("4", "test")
    d = load_split(split, labels=labels)
    base, inc = d.reconstruct()
    if not np.array_equal(base, d.baseline) or not np.array_equal(inc, d.incumbent):
        raise AssertionError((str(split), np.max(abs(base-d.baseline)), np.max(abs(inc-d.incumbent))))
    report = {"split": str(split), "rows": len(d.rows), "queries": len(group_starts(d.group)),
              "exact_v2_scores": True, "exact_v3_scores": True}
    if labels:
        metric = PreparedNDCG(d.group, d.item, d.y)
        score = metric.mean(inc)
        report.update(eligible=int((metric.ideal > 0).sum()), v3_ndcg=score)
        if key in ("0", "1", "2", "3"):
            ref = metadata(d.root / "results_all_days/report.json")["days"][key]["ndcg"]["v3"]
            np.testing.assert_allclose(score, ref, rtol=0, atol=1e-14)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("splits", nargs="*", default=["day0_fold0", "day0_fold1", 0, 1, 2, 3, 4, "test"])
    options = cli.parse_args()
    for name in options.splits:
        print(json.dumps(verify(name)), flush=True)
