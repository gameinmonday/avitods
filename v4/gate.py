"""Sequential, matched five-fold ranking experiments starting from the frozen v3 champion."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, paired_delta, standardize_by_query
from v2.ensemble import write_json
from v3.common import Rows, d3_metric, mixture, save

V4 = ROOT / "v4"
OUT = V4 / "selection"
V3 = ROOT / "v3"
CHAMPION = V3 / "selection" / "shortlist"
BATCH = ("rank_svm", "knn", "xgb", "cat_pairlogit", "siamese", "swap_gain")
EXTRA = ("buyer_repeat",)
GRID = (0., .05, .10, .20, .35, .50, .75, 1.)
FOLDS = 5
GAIN_FLOOR = .0005
MIN_FOLD_WINS = 3
POLICY = "v4-matched-query-cv"


@dataclass(frozen=True)
class Candidate:
    name: str
    valid: str
    early: str
    test: str
    fold_valid: str | None = None

    def scores(self, rows: Rows, fold: int | None = None) -> np.ndarray:
        if fold is None or self.fold_valid is None:
            return rows.read_path(getattr(self, rows.key))
        if "{fold}" not in self.fold_valid:
            raise ValueError("--fold-valid must include the literal {fold}")
        file = ROOT / self.fold_valid.format(fold=fold)
        pred = np.load(file, mmap_mode="r")
        if pred.shape == (rows.source_len,):
            pred = pred[rows.score_idx]
        if pred.shape != rows.group.shape or not np.isfinite(pred).all():
            raise ValueError(f"{file} must score every day-3 row in canonical order")
        return pred


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def score_path(folder: Path, fold: int | None) -> Path:
    return folder / ("inc_d3.npy" if fold is None else f"inc_fold{fold}.npy")


def load_scores(folder: Path, fold: int | None, shape: tuple[int, ...]) -> np.ndarray:
    values = np.load(score_path(folder, fold), mmap_mode="r")
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"invalid incumbent array at {score_path(folder, fold)}")
    return values


def initialize() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pointer = OUT/"state.json"
    if pointer.exists():
        state = read_json(pointer)
        if state["policy"] != POLICY or state["v3_state_sha256"] != sha(V3/"selection/state.json"):
            raise ValueError("the incumbent or protocol has changed")
        if any(sha(ROOT/name) != digest for name, digest in state["v3_predictions_sha256"].items()):
            raise ValueError("a frozen v3 prediction array has changed")
        return
    rows = Rows("d3")
    metric, eligible, ids = d3_metric(rows)
    reference = pd.read_csv(CHAMPION/"day3_oof.csv.gz")
    np.testing.assert_array_equal(reference.query_index, metric.group_ids[eligible])
    np.testing.assert_array_equal(reference.fold, ids)
    full = load_scores(CHAMPION, None, rows.group.shape)
    np.testing.assert_array_equal(full, rows.read_path(str(V3/"final_valid.npy")))
    for j in range(FOLDS):
        part = ids == j
        pred = load_scores(CHAMPION, j, rows.group.shape)
        np.testing.assert_allclose(metric.per_query(pred)[eligible][part], reference.candidate[part],
                                   atol=2e-15, rtol=0)
    files = [score_path(CHAMPION, j) for j in [None, *range(FOLDS)]]
    files += [V3/f"final_{split}.npy" for split in ("valid", "early", "test")]
    write_json(pointer, {"policy": POLICY, "order": list((*BATCH, *EXTRA)), "grid": GRID,
               "min_gain": GAIN_FLOOR, "min_fold_wins": MIN_FOLD_WINS, "steps": [],
               "consecutive_failures": 0, "frozen": False,
               "v3_state_sha256": sha(V3/"selection/state.json"),
               "v3_predictions_sha256": {str(f.relative_to(ROOT)): sha(f) for f in files}})
    print("Verified published v3 arrays, every fold ID, and held-out per-query NDCGs.")


def choose_share(metric: PreparedNDCG, rows: Rows, eligible: np.ndarray,
                 train: np.ndarray, old: np.ndarray, new: np.ndarray
                 ) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Return coefficient, training score, incumbent/selected per-query held-back scores."""
    z_old = standardize_by_query(rows.group, old)
    z_new = standardize_by_query(rows.group, new)
    reference = metric.per_query(old)[eligible]
    share, best_per = 0., reference
    best_mean = float(reference[train].mean())
    for weight in GRID[1:]:
        pred = new if weight == 1 else (1-weight)*z_old + weight*z_new
        per = metric.per_query(pred)[eligible]
        mean = float(per[train].mean())
        if mean > best_mean + 1e-14:
            share, best_per, best_mean = weight, per, mean
    return share, best_mean, reference[~train], best_per[~train]


def assess(spec: Candidate, state: dict[str, Any]) -> None:
    for step in state["steps"]:
        if step["name"] == spec.name:
            if step["candidate"] != asdict(spec):
                raise ValueError("this candidate name was already used with other paths")
            print(json.dumps(step, indent=2))
            return
    if state["frozen"]:
        raise ValueError("the selection is frozen")
    finished = len(state["steps"])
    schedule = (*BATCH, *EXTRA)
    if finished >= len(schedule) or spec.name != schedule[finished]:
        raise ValueError(f"next declared candidate: {schedule[finished:finished+1]}")
    accepted = [s for s in state["steps"] if s["accepted"]]
    previous = OUT/accepted[-1]["name"] if accepted else CHAMPION
    rows = Rows("d3")
    metric, eligible, fold = d3_metric(rows)
    old_oof = np.empty(len(fold))
    new_oof = np.empty(len(fold))
    base_oof = np.empty(len(fold))
    fold_fits = []
    for j in range(FOLDS):
        train = fold != j
        old = load_scores(previous, j, rows.group.shape)
        new = spec.scores(rows, j)
        w, fit_mean, prev, trial = choose_share(metric, rows, eligible, train, old, new)
        old_oof[~train] = prev
        new_oof[~train] = trial
        if not accepted:
            base_oof[~train] = prev
        else:
            base = metric.per_query(load_scores(CHAMPION,j,rows.group.shape))[eligible]
            base_oof[~train] = base[~train]
        fold_fits.append({"fold": j, "share": w, "training_ndcg": fit_mean,
                          "delta": float((trial-prev).mean())})
    old = load_scores(previous,None,rows.group.shape)
    full_share, full_ndcg, _, _ = choose_share(metric, rows, eligible, np.ones_like(fold,dtype=bool),
                                               old, spec.scores(rows))
    delta = paired_delta(new_oof, old_oof)
    wins = sum(m["delta"] > 0 for m in fold_fits)
    passed = bool(delta["mean"] >= GAIN_FLOOR and wins >= MIN_FOLD_WINS and full_share>0)
    folder = OUT/spec.name
    folder.mkdir(exist_ok=True)
    if passed:
        for j, item in enumerate(fold_fits):
            before = load_scores(previous, j, rows.group.shape)
            save(score_path(folder,j), mixture(rows.group,before,spec.scores(rows,j),item["share"]))
        save(score_path(folder,None),mixture(rows.group,old,spec.scores(rows),full_share))
    full_v3 = metric.per_query(load_scores(CHAMPION,None,rows.group.shape))[eligible]
    report = {"policy": POLICY, "name": spec.name, "candidate": asdict(spec),
              "incumbent": [s["name"] for s in accepted], "accepted": passed,
              "fold_wins": wins, "folds": fold_fits, "delta": delta,
              "full_day3_share": full_share, "full_day3_score": full_ndcg,
              "incumbent_oof": float(old_oof.mean()), "candidate_oof": float(new_oof.mean()),
              "delta_to_fold_fitted_v3": paired_delta(new_oof,base_oof),
              "delta_to_v3_fit_on_all_day3": paired_delta(new_oof,full_v3)}
    write_json(folder/"assessment.json",report)
    dest = folder/"day3_oof.csv.gz"
    tmp = dest.with_suffix(".partial")
    pd.DataFrame({"query_index": metric.group_ids[eligible], "fold": fold, "candidate": new_oof,
                  "incumbent": old_oof, "fold_v3": base_oof, "full_v3": full_v3}
                 ).to_csv(tmp,index=False,compression="gzip",float_format="%.17g")
    tmp.replace(dest)
    step = {key:report[key] for key in ("name","candidate","accepted","fold_wins","delta","full_day3_share")}
    state["steps"].append(step)
    state["consecutive_failures"] = 0 if passed else state["consecutive_failures"]+1
    write_json(OUT/"state.json",state)
    print(json.dumps(step,indent=2))


def freeze(state: dict[str, Any]) -> None:
    if state["frozen"]:
        return
    if len(state["steps"]) < len((*BATCH, *EXTRA)):
        raise ValueError("all declared candidates must be evaluated before freezing")
    state["frozen"] = True
    write_json(OUT/"state.json",state)


def materialize(state: dict[str, Any]) -> None:
    if not state["frozen"]:
        raise ValueError("freeze the selection before materializing predictions")
    accepted = [r for r in state["steps"] if r["accepted"]]
    for split in ("valid", "early", "test"):
        rows = Rows(split)
        pred = rows.read_path(str(V3/f"final_{split}.npy"))
        for step in accepted:
            candidate = Candidate(**step["candidate"])
            pred = mixture(rows.group,pred,candidate.scores(rows),step["full_day3_share"])
        save(V4/f"final_{split}.npy",pred)
    print("Frozen prediction arrays written under v4/.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "freeze", "materialize"):
        sub.add_parser(name)
    command = sub.add_parser("assess")
    command.add_argument("name")
    for field in ("valid", "early", "test"):
        command.add_argument("--"+field,required=True)
    command.add_argument("--fold-valid",help="fold-specific day-3 or full-validation array containing {fold}")
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        initialize()
        state = read_json(OUT/"state.json")
        if args.command=="assess":
            assess(Candidate(args.name,args.valid,args.early,args.test,args.fold_valid), state)
        elif args.command=="freeze":
            freeze(state)
        elif args.command=="materialize":
            materialize(state)


if __name__=="__main__":
    main()
