"""Freeze ranking ensemble weights on day 3, then audit or pack the frozen model."""
import argparse
import base64
import functools
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zlib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, group_starts, paired_delta, standardize_by_query
from v2.stack import compare_stack


ANCHOR = "old_40_60"
STEPS = ((.125, .25, .5, .75, 1.), (.125, .25, .5))
FOLDS = 5
SEED = 374021
GREEDY_POLICY = "day3-query-greedy-v1"
POLICY = "crossfit-greedy-and-listwise-stack-v2"


def write_json(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    tmp.replace(path)


def load_manifest(path):
    spec = json.loads(path.read_text())
    if not isinstance(spec["anchor"], list) or len(spec["anchor"]) != 2:
        raise ValueError("anchor must give the old LightGBM followed by the old neural net")
    if not isinstance(spec["candidates"], list):
        raise ValueError("candidates must be a list")
    names = [entry["name"] for entry in spec["anchor"] + spec["candidates"]]
    if len(set(names)) != len(names) or {ANCHOR, "selected", "pctr"} & set(names):
        raise ValueError("component names must be distinct and not reserved")
    for entry in spec["anchor"] + spec["candidates"]:
        if not isinstance(entry["name"], str) or not entry["name"]:
            raise ValueError("component names must be nonempty strings")
        for split in ("valid", "early", "test"):
            if not isinstance(entry.get(split), str) or not entry[split]:
                raise ValueError(f"{entry['name']} requires a {split} prediction path")
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    return spec, digest


def read_arr(cache, name):
    return np.load(cache / (name + ".npy"), mmap_mode="r")


class Split:
    """Load labels only for the requested day. Predictions stay aligned to source rows."""

    def __init__(self, split):
        cache = ROOT / ("fold2/cache" if split == "early" else "cache")
        self.split = split
        self.y = self.pctr = None
        if split in (3, 4):
            self.key = "valid"
            all_day = read_arr(cache, "day_train")
            valid = read_arr(cache, "valid_mask")
            self.score_rows = all_day[valid] == split
            self.input_length = int(valid.sum())
            data_rows = np.flatnonzero(valid & (all_day == split))
            part = "train"
        else:
            self.key = split
            part = "test"
            self.input_length = len(read_arr(cache, "g_test"))
            self.score_rows = data_rows = slice(None)
        self.group = read_arr(cache, "g_" + part)[data_rows]
        self.item = read_arr(cache, "item_" + part)[data_rows]
        if self.key != "test":
            self.y = read_arr(cache, "y_" + part)[data_rows]
            names = json.loads((cache / "names.json").read_text())
            self.pctr = read_arr(cache, "X_" + part)[data_rows, names.index("pctr")]

    def read(self, entry):
        values = np.load(ROOT / entry[self.key], mmap_mode="r")
        if values.shape != (self.input_length,):
            raise ValueError(f"{entry['name']} {self.key}: {values.shape} instead of {(self.input_length,)}")
        selected = values[self.score_rows]
        if not np.isfinite(selected).all():
            raise ValueError(f"{entry['name']} has nonfinite scores")
        return selected


def components(spec, split, needed, skip_missing=False):
    base = [standardize_by_query(split.group, split.read(entry)) for entry in spec["anchor"]]
    raw = {entry["name"]: values for entry, values in zip(spec["anchor"], base)}
    z = {ANCHOR: .4 * base[0] + .6 * base[1]}
    missing = []
    for entry in spec["candidates"]:
        name = entry["name"]
        if name not in needed:
            continue
        if not (ROOT / entry[split.key]).is_file() and skip_missing:
            missing.append(name)
            continue
        values = split.read(entry)
        z[name] = standardize_by_query(split.group, values)
        raw[name] = values
    return z, raw, missing


def blend(z, weights):
    participating = [(name, weight) for name, weight in sorted(weights.items()) if weight > 0]
    if len(participating) == 1:
        return z[participating[0][0]]
    out = np.zeros_like(z[participating[0][0]], dtype=np.float64)
    for name, weight in participating:
        out += weight * z[name]
    return out


def add_component(weights, name, share):
    result = {key: w * (1 - share) for key, w in weights.items() if w * (1 - share) > 0}
    result[name] = share
    return result


def select_weights(metric, components_z, return_oof=False):
    # Evaluate fixed predictions independently per query. Fold fitting below sees
    # only query-level NDCGs for its own training portion, including tie breaks.
    nonempty = metric.ideal > 0
    qcount = int(nonempty.sum())
    if qcount < 2 * FOLDS:
        raise ValueError("too few queries with a positive action for the five-fold selection")
    query_fold = np.empty(qcount, dtype=np.int16)
    query_fold[np.random.default_rng(SEED).permutation(qcount)] = np.arange(qcount) % FOLDS

    @functools.lru_cache(maxsize=None)
    def score(key):
        return metric.per_query(blend(components_z, dict(key)))[nonempty]

    def per(weights):
        return score(tuple(sorted(weights.items())))

    def greedy(training):
        weights = {ANCHOR: 1.}
        best = float(per(weights)[training].mean())
        for shares in STEPS:
            choice = None
            for name in sorted(components_z.keys() - {ANCHOR} - weights.keys()):
                for share in shares:
                    trial = add_component(weights, name, share)
                    ndcg = float(per(trial)[training].mean())
                    if ndcg > best + 1e-14:
                        best, choice = ndcg, trial
            if choice is None:
                break
            weights = choice
        return weights

    reference = per({ANCHOR: 1.})
    oof = np.empty_like(reference)
    folds = []
    for j in range(FOLDS):
        holdout = query_fold == j
        weights = greedy(~holdout)
        pred = per(weights)[holdout]
        oof[holdout] = pred
        folds.append({"fold": j, "n_queries": int(holdout.sum()), "weights": weights,
                      "delta": float((pred - reference[holdout]).mean())})
    delta = paired_delta(oof, reference)
    accepted = bool(delta["mean"] > 0 and sum(f["delta"] > 0 for f in folds) >= 3)
    all_weights = greedy(np.ones(qcount, dtype=bool))
    selected = all_weights if accepted else {ANCHOR: 1.}
    report = {"policy": GREEDY_POLICY, "split_seed": SEED, "step_weights": STEPS,
            "eligible_queries": qcount, "day3_old": float(reference.mean()),
            "day3_greedy_oof": float(oof.mean()), "oof_minus_old": delta,
            "folds": folds, "accepted": accepted, "full_day3_greedy": all_weights,
            "weights": selected, "day3_selected_in_sample": float(per(selected).mean())}
    if return_oof:
        return report, {"query_index": metric.group_ids[nonempty], "fold": query_fold,
                        "old": reference, "greedy": oof}
    return report


def add_base_columns(spec, z, raw):
    return {**z, **{c["name"]: raw[c["name"]] for c in spec["anchor"]}}


def choose(spec, digest, out):
    split = Split(3)
    names = {c["name"] for c in spec["candidates"]}
    z, raw, _ = components(spec, split, names)
    met = PreparedNDCG(split.group, split.item, split.y)
    choice, matched = select_weights(met, z, return_oof=True)
    names = [c["name"] for c in spec["anchor"]]
    stack_columns = add_base_columns(spec, z, raw)
    del stack_columns[ANCHOR]
    stack, matched["stack"] = compare_stack(met, names, stack_columns, matched, blend)
    choice["policy"] = POLICY
    choice["greedy_accepted"] = choice["accepted"]
    choice["greedy_oof_minus_old"] = choice["oof_minus_old"]
    choice["stack"] = stack
    if stack["accepted"]:
        choice["selected_policy"] = "softmax_stack"
        choice["weights"] = stack["full"]["weights"]
        choice["accepted"] = True
        choice["day3_selected_in_sample"] = stack["day3_in_sample"]
    else:
        choice["selected_policy"] = "greedy" if choice["greedy_accepted"] else "old"
    key = "stack" if stack["accepted"] else choice["selected_policy"]
    matched["selected_rule"] = matched[key]
    choice["day3_selected_oof"] = float(matched[key].mean())
    choice["oof_minus_old"] = paired_delta(matched[key], matched["old"])
    audit_path = out / "day3_oof.csv.gz"
    tmp = audit_path.with_suffix(".partial")
    pd.DataFrame(matched).to_csv(tmp, index=False, compression="gzip", float_format="%.17g")
    tmp.replace(audit_path)
    choice["day3_standalone"] = {name: met.mean(values) for name, values in raw.items()}
    choice["manifest_hash"] = digest
    choice["manifest"] = spec
    write_json(out / "choice.json", choice)
    print(json.dumps({key: choice[key] for key in ["selected_policy", "weights", "day3_old", "day3_greedy_oof", "day3_selected_oof", "oof_minus_old"]}, indent=2))


def frozen_choice(out, digest):
    choice = json.loads((out / "choice.json").read_text())
    if choice["policy"] not in (GREEDY_POLICY, POLICY) or choice["manifest_hash"] != digest:
        raise ValueError("choice.json was frozen for a different manifest or selection policy")
    return choice


def audit(spec, digest, out):
    choice = frozen_choice(out, digest)
    weights = choice["weights"]
    report = {"policy": choice["policy"], "weights": weights, "manifest_hash": digest}
    candidates = {c["name"] for c in spec["candidates"]}
    for day, split in [(2, Split("early")), (4, Split(4))]:
        z, raw, missing = components(spec, split, candidates, skip_missing=True)
        z = add_base_columns(spec, z, raw)
        if set(missing) & weights.keys():
            raise FileNotFoundError(f"selected component(s) missing on day {day}: {set(missing) & weights.keys()}")
        met = PreparedNDCG(split.group, split.item, split.y)
        old = met.per_query(z[ANCHOR])
        selected = met.per_query(blend(z, weights))
        ablation = {}
        for omitted in weights:
            remainder = {k: w for k, w in weights.items() if k != omitted}
            if not remainder and omitted == ANCHOR:
                continue
            total = sum(remainder.values())
            remaining = {k: w / total for k, w in remainder.items()} if total else {ANCHOR: 1.}
            without = met.per_query(blend(z, remaining))
            ablation[omitted] = {"without": float(np.nanmean(without)),
                                 "full_minus_without": paired_delta(selected, without)}
        standalone = {name: met.mean(val) for name, val in raw.items()}
        report[f"day{day}"] = {"queries": len(met.ideal), "positive_queries": int((met.ideal > 0).sum()),
            "pctr": met.mean(split.pctr), ANCHOR: float(np.nanmean(old)),
            "selected": float(np.nanmean(selected)), "selected_minus_old": paired_delta(selected, old),
            "standalone": standalone, "ablation": ablation, "unavailable_standalone": missing}
    write_json(out / "validation.json", report)
    print(json.dumps({day: report[day]["selected_minus_old"] for day in ("day2", "day4")}, indent=2))


def top_indices(split, scores):
    sizes = np.diff(np.r_[group_starts(split.group), len(split.group)])
    ranking = np.lexsort((split.item, -scores, split.group))
    position = np.arange(len(scores)) - np.repeat(np.r_[0, sizes.cumsum()[:-1]], sizes)
    return split.item[ranking[position < 10]], sizes


def export(spec, digest, out):
    weights = frozen_choice(out, digest)["weights"]
    split = Split("test")
    z, raw, _ = components(spec, split, set(weights))
    z = add_base_columns(spec, z, raw)
    pred = blend(z, weights)
    if not np.isfinite(pred).all():
        raise ValueError("test scores must be finite")
    keys = ["search_id", "item_id"]
    dtypes = {name: "string" for name in keys}
    test = pd.read_csv(ROOT/"data/test.csv.gz", usecols=keys, dtype=dtypes, keep_default_na=False)
    template = pd.read_csv(ROOT/"data/sample_submission.csv", dtype=dtypes, keep_default_na=False)
    if template.columns.tolist() != [*keys, "score"] or len(test) != len(pred):
        raise ValueError("template columns or test length mismatch")
    if test.equals(template[keys]):
        template["score"] = pred
    else:
        template = template[keys].merge(test.assign(score=pred), on=keys, how="left", sort=False, validate="one_to_one")
    with tempfile.TemporaryDirectory(dir=out) as folder:
        stage = Path(folder)
        csvpath = stage/"submission.csv"
        packed_path = stage/"submission-top10.txt"
        template.to_csv(csvpath, index=False, float_format="%.17g")
        subprocess.run([sys.executable, str(ROOT/"data/pack_submission.py"), str(csvpath),
                        "--candidates", str(ROOT/"data/test.csv.gz"), "--output", str(packed_path)], check=True)
        lines = packed_path.read_text(encoding="ascii").splitlines()
        fingerprint = hashlib.sha256()
        for query, item in test.itertuples(index=False, name=None):
            fingerprint.update(f"{len(query)}:{query}{len(item)}:{item}".encode())
        if len(lines) != 3 or lines[:2] != ["BOOTCAMP-TOP10-1", fingerprint.hexdigest()]:
            raise ValueError("unexpected header or candidate fingerprint")
        expected, sizes = top_indices(split, pred)
        dtype = "u1" if sizes.max() <= 256 else "<u2" if sizes.max() <= 65536 else "<u4"
        decoded = np.frombuffer(zlib.decompress(base64.b64decode(lines[2], validate=True)), dtype=dtype)
        np.testing.assert_array_equal(decoded, expected)
        old, _ = top_indices(split, z[ANCHOR])
        starts = np.r_[0, np.minimum(sizes, 10).cumsum()[:-1]]
        different = old != decoded
        with csvpath.open("rb") as src, gzip.GzipFile(str(stage/"submission.csv.gz"), "wb", compresslevel=4, mtime=0) as dst:
            shutil.copyfileobj(src, dst, length=1024**2)
        stats = {"rows": len(pred), "queries": len(sizes), "top_indices": len(decoded),
                 "queries_with_changed_top1": int(different[starts].sum()),
                 "queries_with_changed_top10_order": int(np.logical_or.reduceat(different, starts).sum()),
                 "packed_bytes": packed_path.stat().st_size,
                 "packed_sha256": hashlib.sha256(packed_path.read_bytes()).hexdigest(),
                 "manifest_hash": digest, "weights": weights}
        for filename in ("submission.csv", "submission.csv.gz", "submission-top10.txt"):
            (stage/filename).replace(out/filename)
    write_json(out/"export.json", stats)
    print(json.dumps(stats, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("choose", "audit", "export"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT/"results_v2")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    spec, digest = load_manifest(args.manifest)
    {"choose": choose, "audit": audit, "export": export}[args.stage](spec, digest, args.out)


if __name__ == "__main__":
    main()
