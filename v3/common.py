"""Chronological ranking experiments with five paired day-3 query folds."""
import argparse
import fcntl
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, group_starts, paired_delta, standardize_by_query
from v2 import ensemble

V3 = ROOT / "v3"
SELECT = V3 / "selection"
SHARES = (0., .05, .10, .20, .35, .50, .75, 1.)
MIN_GAIN = .0005
MIN_WINS = 3
FOLDS = 5


def path(value):
    return ROOT / value


def short(value):
    p = Path(value).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def frozen():
    folder = ROOT / "v2" / "frozen"
    if not (folder / "choice.json").is_file():
        folder = ROOT / "results_v2"
    return json.loads((folder / "choice.json").read_text())


def save(dest, values):
    tmp = dest.with_suffix(".partial.npy")
    np.save(tmp, values)
    tmp.replace(dest)


def cache_file(folder, name):
    return np.load(folder / (name + ".npy"), mmap_mode="r")


class Rows:
    """Load predictors and identifiers without opening any day-2/day-4 labels."""
    def __init__(self, split):
        self.split = split
        self.key = split if split != "d3" else "valid"
        self.cache = ROOT / ("fold2/cache" if split == "early" else "cache")
        self.part = "train" if self.key == "valid" else "test"
        if self.key == "valid":
            vm = cache_file(self.cache, "valid_mask")
            days = cache_file(self.cache, "day_train")
            self.score_idx = np.flatnonzero(days[vm] == 3) if split == "d3" else slice(None)
            self.data_idx = np.flatnonzero(vm)[self.score_idx]
            self.source_len = int(vm.sum())
        else:
            self.data_idx = self.score_idx = slice(None)
            self.source_len = len(cache_file(self.cache, "g_test"))
        self.group = cache_file(self.cache, "g_" + self.part)[self.data_idx]
        self.item = cache_file(self.cache, "item_" + self.part)[self.data_idx]

    def read(self, entry):
        return self.read_path(entry[self.key])

    def read_path(self, filename):
        values = np.load(path(filename), mmap_mode="r")
        if values.shape != (self.source_len,):
            raise ValueError(f"{filename}: expected {(self.source_len,)}, got {values.shape}")
        result = values[self.score_idx]
        if not np.isfinite(result).all():
            raise ValueError(f"nonfinite scores in {filename}")
        return result

    def features(self, block, names):
        keys = "names" if block == "X" else block + "_names"
        keys = json.loads((self.cache/(keys+".json")).read_text())
        data = cache_file(self.cache, block + "_" + self.part)
        return np.column_stack([data[:, keys.index(n)][self.data_idx] for n in names])


def d3_metric(rows):
    if rows.split != "d3":
        raise ValueError("assessment accepts day 3 only")
    labels = cache_file(rows.cache, "y_train")[rows.data_idx]
    metric = PreparedNDCG(rows.group, rows.item, labels)
    eligible = metric.ideal > 0
    count = int(eligible.sum())
    fold = np.empty(count, dtype=np.int16)
    fold[np.random.default_rng(ensemble.SEED).permutation(count)] = np.arange(count) % FOLDS
    return metric, eligible, fold


def v2_columns(rows, need):
    spec = frozen()["manifest"]
    z, raw, _ = ensemble.components(spec, rows, set(need))
    return ensemble.add_base_columns(spec, z, raw)


def baseline():
    choice = frozen()
    if choice["selected_policy"] != "softmax_stack":
        raise ValueError("the reference is the published v2 softmax stack")
    SELECT.mkdir(parents=True, exist_ok=True)
    for split in ("valid", "early", "test", "d3"):
        rows = Rows(split)
        if split == "d3":
            fold_models = choice["stack"]["folds"]
            cols = v2_columns(rows, set().union(*(m["weights"] for m in fold_models)))
            for model in fold_models:
                val = ensemble.blend(cols, model["weights"])
                save(SELECT/f"baseline_fold{model['fold']}.npy", val)
        else:
            cols = v2_columns(rows, choice["weights"])
            save(V3/f"baseline_{split}.npy", ensemble.blend(cols, choice["weights"]))
    print("Reconstructed frozen v2 predictions and five held-out day-3 configurations.", flush=True)


def state():
    filename = SELECT/"state.json"
    if filename.exists():
        return json.loads(filename.read_text())
    return {"frozen_v2_hash": frozen()["manifest_hash"], "steps": [], "consecutive_failures": 0}


def mixture(group, old, new, weight):
    if weight == 0:
        return old
    if weight == 1:
        return new
    return (1-weight)*standardize_by_query(group,old)+weight*standardize_by_query(group,new)


def fold_path(template, fold):
    if "{fold}" not in template:
        raise ValueError("the fold filename must include {fold}")
    return path(template.format(fold=fold))


def d3_candidate(rows, spec, fold=None):
    if fold is None or not spec.get("fold_valid"):
        return rows.read_path(spec["valid"])
    filename = fold_path(spec["fold_valid"], fold)
    scores = np.load(filename, mmap_mode="r")
    if len(scores) == rows.source_len:
        scores = scores[rows.score_idx]
    if scores.shape != rows.group.shape or not np.isfinite(scores).all():
        raise ValueError(f"{filename} must give finite scores for all day-3 or all validation rows")
    return scores


def current_d3(rows, accepted, fold=None):
    if fold is None:
        if accepted:
            return np.load(SELECT/accepted[-1]["name"]/"inc_d3.npy", mmap_mode="r")
        return rows.read_path(short(V3/"baseline_valid.npy"))
    folder = SELECT/accepted[-1]["name"] if accepted else SELECT
    prefix = "inc_" if accepted else "baseline_"
    return np.load(folder/f"{prefix}fold{fold}.npy", mmap_mode="r")


def assess(spec):
    SELECT.mkdir(parents=True,exist_ok=True)
    with (SELECT/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _assess(spec)


def _assess(spec):
    name = spec["name"]
    if not name or Path(name).name != name or name in (".",".."):
        raise ValueError("invalid candidate name")
    record = state()
    for previous in record["steps"]:
        if previous["name"] == name:
            if previous["candidate"] != spec:
                raise ValueError(f"{name} already assessed using different files")
            print(json.dumps(previous,indent=2)); return previous
    folder = SELECT/name
    folder.mkdir(parents=True,exist_ok=True)
    accepted = [s for s in record["steps"] if s["accepted"]]
    rows = Rows("d3")
    metric, eligible, fold = d3_metric(rows)
    def per(pred):
        return metric.per_query(pred)[eligible]

    fixed = per(current_d3(rows, accepted))
    frozen_v2 = per(current_d3(rows, []))
    prev_oof = np.empty_like(fixed)
    new_oof = np.empty_like(fixed)
    v2_oof = np.empty_like(fixed)
    fixed_prev = current_d3(rows, accepted)
    fits = []
    winning_fold_shares = []
    for j in [*range(FOLDS), None]:
        old = current_d3(rows, accepted, j) if j is not None else fixed_prev
        new = d3_candidate(rows, spec, j)
        old_z = standardize_by_query(rows.group,old)
        new_z = standardize_by_query(rows.group,new)
        valid = fold == j if j is not None else np.zeros(len(fold), dtype=bool)
        best_w, best_score = 0., -np.inf
        for w in SHARES:
            pred = old if w==0 else new if w==1 else (1-w)*old_z + w*new_z
            values = per(pred)
            if w==0:
                reference = values
            mean = float(values[~valid].mean())
            if mean > best_score+1e-14:
                best_w,best_score,best = w,mean,values
        if j is None:
            full_share = best_w
            full_score = best_score
        else:
            prev_oof[valid] = reference[valid]
            new_oof[valid] = best[valid]
            v2_oof[valid] = per(current_d3(rows, [], j))[valid] if accepted else reference[valid]
            winning_fold_shares.append(best_w)
            fits.append({"fold":j,"share":best_w,"training_ndcg":best_score,
                         "delta":float((best[valid]-reference[valid]).mean())})
    delta = paired_delta(new_oof,prev_oof)
    win_count = sum(f["delta"]>0 for f in fits)
    passed = bool(delta["mean"] >= MIN_GAIN and win_count >= MIN_WINS and full_share>0)
    if passed:
        for j,w in enumerate(winning_fold_shares):
            before = current_d3(rows,accepted,j)
            after = mixture(rows.group,before,d3_candidate(rows,spec,j),w)
            save(folder/f"inc_fold{j}.npy",after)
        save(folder/"inc_d3.npy",mixture(rows.group,fixed_prev,d3_candidate(rows,spec),full_share))
    audit = {"name":name,"candidate":spec,"incumbent":[s["name"] for s in accepted],
             "alpha_grid":SHARES,"min_delta":MIN_GAIN,"min_fold_wins":MIN_WINS,
             "folds":fits,"fold_wins":win_count,"full_day3_share":full_share,
             "full_day3_score":full_score,"new_oof":float(new_oof.mean()),
             "incumbent_oof":float(prev_oof.mean()),"delta":delta,
             "delta_to_full_fit_incumbent":paired_delta(new_oof,fixed),
             "delta_to_frozen_v2":paired_delta(new_oof,frozen_v2),
             "delta_to_fold_fitted_v2":paired_delta(new_oof,v2_oof),"accepted":passed}
    per_path=folder/"day3_oof.csv.gz"
    pd.DataFrame({"query_index":metric.group_ids[eligible],"fold":fold,"candidate":new_oof,
                  "incumbent":prev_oof,"full_incumbent":fixed,"full_v2":frozen_v2,
                  "fold_v2":v2_oof}).to_csv(per_path,index=False,float_format="%.17g")
    ensemble.write_json(folder/"assessment.json",audit)
    step = {key:audit[key] for key in ["name","candidate","accepted","full_day3_share","delta","fold_wins"]}
    record["steps"].append(step)
    record["consecutive_failures"] = 0 if passed else record["consecutive_failures"]+1
    ensemble.write_json(SELECT/"state.json",record)
    print(json.dumps(step,indent=2),flush=True)
    return step


def materialize():
    record=state()
    accepted=[s for s in record["steps"] if s["accepted"]]
    for split in ("valid","test","early"):
        rows=Rows(split)
        pred=rows.read_path(short(V3/f"baseline_{split}.npy"))
        for step in accepted:
            spec=step["candidate"]
            pred=mixture(rows.group,pred,rows.read(spec),step["full_day3_share"])
        save(V3/f"final_{split}.npy",pred)
    print("Final coefficients applied:",[s["name"] for s in accepted])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("baseline")
    a=sub.add_parser("assess")
    a.add_argument("name")
    for split in ("valid","early","test"):
        a.add_argument("--"+split,required=True,help="path relative to ranking/ or absolute")
    a.add_argument("--fold-valid",help="optional day3-only or full-validation paths containing {fold}")
    sub.add_parser("materialize")
    args=parser.parse_args()
    if args.command=="baseline": baseline()
    elif args.command=="materialize": materialize()
    else:
        spec={"name":args.name,**{s:short(path(getattr(args,s))) for s in ("valid","early","test")}}
        if args.fold_valid: spec["fold_valid"]=short(path(args.fold_valid))
        assess(spec)


if __name__=="__main__":
    main()
