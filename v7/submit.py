"""Build the frozen V3 + tiny-model test submission from raw data or cached component scores."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "v3"), str(ROOT)]
from common import mixture
from release import KEYS, TYPES, export_files, sha
from v3.submit import run
from v2.ensemble import write_json


def test_score(path, keys):
    """Allow canonical .npy arrays or a competition CSV of keyed scores."""
    path = Path(path)
    if path.suffix == ".npy":
        score = np.load(path, mmap_mode="r", allow_pickle=False)
    else:
        table = pd.read_csv(path, dtype=TYPES, keep_default_na=False, float_precision="round_trip")
        if list(table.columns) != KEYS + ["score"]:
            raise ValueError(f"Expected columns search_id,item_id,score in {path}")
        if len(table) != len(keys) or table.duplicated(KEYS).any():
            raise ValueError(f"Expected one row per test key in {path}")
        if not table[KEYS].equals(keys):
            table = keys.merge(table, on=KEYS, how="left", sort=False, validate="one_to_one")
        score = pd.to_numeric(table.score, errors="raise").to_numpy()
    if score.shape != (len(keys),) or not np.isfinite(score).all():
        raise ValueError(f"Expected one finite score per test pair in {path}")
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("selected", "simple_blend", "tiny_shortlist"), default="selected",
                        help="Frozen day-3 winner, a positive tiny-score blend or the tiny-featured shortlist")
    parser.add_argument("--tiny-weight", type=float, help="Use an explicit positive tiny-model share for simple_blend, e.g. 0.20")
    parser.add_argument("--reuse", action="store_true", help="Reuse existing V3 and tiny scores; fit the augmented shortlist only if its test prediction is missing")
    parser.add_argument("--v3-scores", type=Path, default=ROOT / "v3/final_test.npy")
    parser.add_argument("--tiny-scores", type=Path, help="Raw tiny scores as .npy or keyed CSV, for simple_blend")
    parser.add_argument("--out", type=Path, help="Defaults to results_v7_hybrid/<method>")
    args = parser.parse_args()
    config_path = HERE / "reference/choice.json"
    recipe = json.loads(config_path.read_text())
    family = recipe["selected_family"] if args.method == "selected" else args.method
    variant = family
    weight = float(recipe["simple_weight"])
    if args.tiny_weight is not None:
        if args.method == "tiny_shortlist" or not 0 < args.tiny_weight < 1:
            parser.error("--tiny-weight requires a simple blend and a value strictly between zero and one")
        family = "simple_blend"
        weight = args.tiny_weight
        variant = f"{family}_w{weight:g}"
    output = args.out or ROOT / "results_v7_hybrid" / variant
    if output.resolve() in {(ROOT / name).resolve() for name in ("results", "results_v2", "results_v3")}:
        parser.error("Choose a separate output directory for the hybrid")
    if family not in ("simple_blend", "tiny_shortlist"):
        raise ValueError(f"Unrecognized frozen model {family}")
    if args.tiny_scores is not None and family != "simple_blend":
        parser.error("--tiny-scores applies only to simple_blend; the shortlist uses all three outcome probabilities")
    if not args.reuse:
        run("v3/submit.py", "--out", "v7/work/v3_submission")
        run("v6/tiny.py", "run", "--stage", "test", "--train", "data/train.csv.gz", "--test", "data/test.csv.gz", "--out", "v6/tiny", "--cache-dir", "v7/work/feature_cache")
    integrated = ROOT / recipe["integrated"]["test"]
    if family == "tiny_shortlist" and (not args.reuse or not integrated.exists()):
        if not (ROOT / "v6/tiny/probs_test.npy").is_file():
            parser.error("Expected v6/tiny/probs_test.npy from tiny.py run --stage test. For a blend with score CSVs use --method simple_blend.")
        if not args.reuse or not (HERE / "oof/test_audit.json").exists():
            run("v7/tiny_oof.py", "test", "--cache-dir", "v7/work/feature_cache")
        run("v7/tiny_shortlist.py", "test")

    data = ROOT / "data"
    keys = pd.read_csv(data / "test.csv.gz", usecols=KEYS, dtype=TYPES, keep_default_na=False)[KEYS]
    baseline = test_score(args.v3_scores, keys)
    if family == "simple_blend":
        if not 0 < weight < 1:
            raise ValueError("The published blend requires a positive share from both models")
        pred = mixture(keys.search_id.to_numpy(), baseline, test_score(args.tiny_scores or ROOT / "v6/tiny/pred_test.npy", keys), weight)
    else:
        pred = test_score(integrated, keys)
    old_hash = json.loads((ROOT / "v3/reference/export.json").read_text())["packed_sha256"]
    report = export_files(data, output, pred, baseline, [family], sha(config_path), old_hash)
    for key in list(report):
        if "v2" in key:
            new_key = key.replace("v2_manifest_hash", "choice_sha256").replace("v2", "v3")
            report[new_key] = report.pop(key)
    report["method"] = family
    if family == "simple_blend":
        report["tiny_weight"] = weight
    write_json(output / "export.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
