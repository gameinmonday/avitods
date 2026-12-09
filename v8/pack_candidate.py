"""Pack a test-order score vector and compare its top ten to the published V3."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "v3"))
sys.path.insert(0, str(ROOT))
from v2.ensemble import write_json
from v3.release import KEYS, TYPES, PackingReference, export_files, sha


def read_scores(path):
    original = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(original, np.ndarray) or original.ndim != 1 or original.dtype.kind not in "iuf":
        raise ValueError("--scores must be a one-dimensional array of real numbers")
    # The official packer parses scores as double precision, including integer inputs.
    with np.errstate(over="ignore", invalid="ignore"):
        scores = np.asarray(original, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("--scores contains a value outside the finite float64 range")
    if original.dtype.kind in "iu":
        # Doubles can still represent some larger integers exactly (including powers of two).
        with np.errstate(over="ignore", invalid="ignore"):
            lossless = np.array_equal(scores.astype(original.dtype), original)
        if not lossless:
            raise ValueError("Integer scores lose precision in the official float64 score format")
    return scores


def published_baseline(test, reference):
    published = ROOT / "results_v3"
    packed = published / "submission-top10.txt"
    manifest = json.loads((published / "export.json").read_text())
    baseline_hash = sha(packed)
    if baseline_hash != manifest["packed_sha256"]:
        raise ValueError("The published V3 answer differs from its export manifest")
    cached = ROOT / "v3" / "final_test.npy"
    if cached.is_file():
        scores = read_scores(cached)
    else:
        frame = pd.read_csv(published / "submission.csv.gz", dtype=TYPES,
                            keep_default_na=False, float_precision="round_trip")
        if len(frame) != len(test) or frame.duplicated(KEYS).any():
            raise ValueError("Invalid pair count or repeated pair in the published V3 CSV")
        values = frame.set_index(KEYS)["score"]
        scores = values.reindex(pd.MultiIndex.from_frame(test)).to_numpy(dtype=np.float64)
    if scores.shape != (len(test),) or not np.isfinite(scores).all():
        raise ValueError("Invalid published V3 scores")
    decoded = reference.verify(packed, scores)
    return scores, decoded, baseline_hash


def changed_sets(before, after, starts):
    ends = np.r_[starts[1:], len(after)]
    return sum(
        not np.array_equal(np.sort(before[lo:hi]), np.sort(after[lo:hi]))
        for lo, hi in zip(starts, ends)
    )


def pack_candidate(scores_file, out):
    """Write submission.csv[.gz], submission-top10.txt and export.json to out."""
    scores_file = Path(scores_file).resolve()
    out = Path(out).resolve()
    if out == (ROOT / "results_v3").resolve():
        raise ValueError("Choose a candidate directory separate from the published V3")
    candidates = ROOT / "data"
    scores = read_scores(scores_file)
    test = pd.read_csv(candidates / "test.csv.gz", usecols=KEYS,
                       dtype=TYPES, keep_default_na=False)[KEYS]
    if scores.shape != (len(test),):
        raise ValueError(f"{len(scores)} scores for {len(test)} test candidates")
    reference = PackingReference(test)
    baseline, old_indices, old_hash = published_baseline(test, reference)
    del test

    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".v8-candidate-", dir=out) as tmp:
        stage = Path(tmp)
        # Shared release code validates template keys and finite scores, verifies the
        # written CSV, runs pack_submission.py and decodes every packed position.
        result = export_files(candidates, stage, scores, baseline,
                              ["v8_candidate"], sha(scores_file), old_hash)
        result["input_scores_sha256"] = result.pop("v2_manifest_hash")
        result["candidate"] = result.pop("accepted")[0]
        audit = {key.replace("v2", "v3"): value for key, value in result.items()}
        new_indices = reference.verify(stage / "submission-top10.txt", scores)
        audit["queries_with_changed_top10_set_vs_v3"] = changed_sets(
            old_indices, new_indices, reference.top_starts)
        audit["top10_positions_changed_vs_v3"] = int(np.count_nonzero(old_indices != new_indices))
        audit["independently_verified_baseline_positions"] = len(old_indices)
        write_json(stage / "export.json", audit)
        for name in ("submission.csv", "submission.csv.gz", "submission-top10.txt", "export.json"):
            (stage / name).replace(out / name)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True, help="1D .npy in original test.csv.gz row order")
    parser.add_argument("--out", type=Path, required=True, help="local candidate output directory")
    args = parser.parse_args()
    print(json.dumps(pack_candidate(args.scores, args.out), indent=2))


if __name__ == "__main__":
    main()
