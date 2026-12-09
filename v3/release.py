"""Audit and package a materialized v3 ensemble after candidate selection."""
import argparse
import base64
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

import common
from common import ROOT, V3
from evaluate import PreparedNDCG, group_starts, paired_delta
from v2 import ensemble

OUTPUT = ROOT / "results_v3"
KEYS = ["search_id", "item_id"]
TYPES = {key: "string" for key in KEYS}


def release_selection():
    decision = common.state()
    manifest_hash = common.frozen()["manifest_hash"]
    if decision["frozen_v2_hash"] != manifest_hash:
        raise ValueError("Selection and baseline refer to different v2 manifests")
    return [step for step in decision["steps"] if step["accepted"]], manifest_hash


def prediction_entry(prefix):
    return {"name": prefix, "valid": f"v3/{prefix}_valid.npy", "early": f"v3/{prefix}_early.npy"}


def summarize(scores, query_count):
    n = len(scores["final"])
    if n == 0 or any(len(v) != n or not np.isfinite(v).all() for v in scores.values()):
        raise ValueError("Invalid eligible-query NDCG arrays")
    return {"queries": int(query_count), "positive_queries": n,
            "ndcg": {name: float(values.mean()) for name, values in scores.items()},
            "final_minus_v2": paired_delta(scores["final"], scores["v2"]),
            "final_minus_v1": paired_delta(scores["final"], scores["v1"]),
            "v2_minus_v1": paired_delta(scores["v2"], scores["v1"])}


def audit_day3(accepted, spec):
    rows = common.Rows("d3")
    metric, eligible, fold = common.d3_metric(rows)
    final = np.empty(int(eligible.sum()), dtype=np.float64)
    v2 = np.empty_like(final)
    for k in range(common.FOLDS):
        subset = fold == k
        baseline = common.current_d3(rows, [], k)
        selected = common.current_d3(rows, accepted, k)
        v2[subset] = metric.per_query(baseline)[eligible][subset]
        final[subset] = metric.per_query(selected)[eligible][subset]
    base, _, _ = ensemble.components(spec, rows, set())
    scores = {"final": final, "v2": v2, "v1": metric.per_query(base[ensemble.ANCHOR])[eligible]}
    report = summarize(scores, len(eligible))
    report["folds"] = common.FOLDS
    report["last_accepted"] = accepted[-1]["name"] if accepted else None
    return report


def audit():
    accepted, manifest_hash = release_selection()
    spec = common.frozen()["manifest"]
    report = {"accepted": [step["name"] for step in accepted], "v2_manifest_hash": manifest_hash,
              "day3_oof": audit_day3(accepted, spec)}
    for day, split_name in [(2, "early"), (4, 4)]:
        split = ensemble.Split(split_name)
        metric = PreparedNDCG(split.group, split.item, split.y)
        eligible = metric.ideal > 0
        base, _, _ = ensemble.components(spec, split, set())
        v2 = split.read(prediction_entry("baseline"))
        final = split.read(prediction_entry("final"))
        if not accepted and not np.array_equal(v2, final):
            raise ValueError(f"Day {day}: scores changed without an accepted extension")
        scores = {"final": metric.per_query(final)[eligible], "v2": metric.per_query(v2)[eligible],
                  "v1": metric.per_query(base[ensemble.ANCHOR])[eligible],
                  "pctr": metric.per_query(split.pctr)[eligible]}
        report[f"day{day}"] = summarize(scores, len(eligible))
    OUTPUT.mkdir(exist_ok=True)
    ensemble.write_json(OUTPUT / "validation.json", report)
    print(json.dumps(report, indent=2), flush=True)


def template_order(test, template, scores):
    if list(template.columns) != [*KEYS, "score"]:
        raise ValueError("Unexpected sample submission columns")
    if len(test) == 0 or scores.shape != (len(test),) or len(template) != len(test):
        raise ValueError("Candidate, template and score lengths must agree")
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite test scores")
    for frame in (test, template):
        if frame[KEYS].isna().any().any() or frame[KEYS].eq("").any().any() or frame.duplicated(KEYS).any():
            raise ValueError("Missing or repeated key pair")
    aligned = template[KEYS].copy()
    if test.equals(aligned):
        aligned["score"] = scores
    else:
        lookup = pd.Series(scores, index=pd.MultiIndex.from_frame(test))
        aligned["score"] = lookup.reindex(pd.MultiIndex.from_frame(aligned)).to_numpy()
    if not np.isfinite(aligned["score"]).all():
        raise ValueError("The template and test contain different keys")
    return aligned


def verify_csv(path, expected):
    consumed = 0
    for part in pd.read_csv(path, chunksize=120_000, dtype=TYPES, keep_default_na=False, float_precision="round_trip"):
        rows = expected.iloc[consumed:consumed + len(part)].reset_index(drop=True)
        if list(part.columns) != [*KEYS, "score"] or not part[KEYS].reset_index(drop=True).equals(rows[KEYS]):
            raise ValueError("Written CSV keys differ from the template order")
        if not np.array_equal(part["score"].to_numpy(), rows["score"].to_numpy()):
            raise ValueError("CSV score round trip changed its values")
        consumed += len(part)
    if consumed != len(expected):
        raise ValueError("Written CSV row count mismatch")


class PackingReference:
    """Derive lexical positions from the actual candidate strings, independently of training caches."""

    def __init__(self, keys):
        canonical = keys.reset_index(drop=True).sort_values(KEYS)
        self.order = canonical.index.to_numpy()
        search = canonical["search_id"].to_numpy()
        starts = group_starts(search)
        self.sizes = np.diff(np.r_[starts, len(search)])
        self.groups = np.repeat(np.arange(len(starts)), self.sizes)
        self.positions = np.arange(len(search)) - np.repeat(starts, self.sizes)
        self.in_top = self.positions < 10
        self.top_starts = np.r_[0, np.minimum(self.sizes, 10).cumsum()[:-1]]
        digest = hashlib.sha256()
        for query, item in canonical.itertuples(index=False, name=None):
            digest.update(f"{len(query)}:{query}{len(item)}:{item}".encode("utf-8"))
        self.fingerprint = digest.hexdigest()

    def indices(self, scores):
        ranking = np.lexsort((self.positions, -scores[self.order], self.groups))
        return self.positions[ranking[self.in_top]]

    def verify(self, path, scores):
        lines = path.read_text(encoding="ascii").splitlines()
        if len(lines) != 3 or lines[:2] != ["BOOTCAMP-TOP10-1", self.fingerprint]:
            raise ValueError("Packed header or test fingerprint mismatch")
        inflater = zlib.decompressobj()
        decoded = inflater.decompress(base64.b64decode(lines[2], validate=True)) + inflater.flush()
        if not inflater.eof or inflater.unused_data or inflater.unconsumed_tail:
            raise ValueError("Malformed compressed index stream")
        size = int(self.sizes.max())
        dtype = "u1" if size <= 256 else "<u2" if size <= 65536 else "<u4"
        actual = np.frombuffer(decoded, dtype=dtype)
        expected = self.indices(scores)
        if not np.array_equal(actual, expected):
            raise ValueError("Packed ranks differ from the independently ranked CSV scores")
        return actual


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_files(data, output, pred, baseline, accepted_names, manifest_hash, old_packed_hash):
    """Stage, round-trip and verify the full release before replacing published files."""
    if baseline.shape != pred.shape or not np.isfinite(baseline).all():
        raise ValueError("Invalid v2 baseline score vector")
    if not accepted_names and not np.array_equal(pred, baseline):
        raise ValueError("Test scores changed without an accepted extension")
    test = pd.read_csv(data / "test.csv.gz", usecols=KEYS, dtype=TYPES, keep_default_na=False)[KEYS]
    template = pd.read_csv(data / "sample_submission.csv", dtype=TYPES, keep_default_na=False)
    aligned = template_order(test, template, pred)
    del template
    reference = PackingReference(test)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        csvpath = stage / "submission.csv"
        packed = stage / "submission-top10.txt"
        compressed = stage / "submission.csv.gz"
        aligned.to_csv(csvpath, index=False, float_format="%.17g")
        verify_csv(csvpath, aligned)
        subprocess.run(
            [sys.executable, str(data / "pack_submission.py"), str(csvpath),
             "--candidates", str(data / "test.csv.gz"), "--output", str(packed)],
            check=True,
        )
        actual = reference.verify(packed, pred)
        changed = actual != reference.indices(baseline)
        csv_hash = sha(csvpath)
        with csvpath.open("rb") as source, gzip.GzipFile(str(compressed), "wb", compresslevel=4, mtime=0) as target:
            shutil.copyfileobj(source, target, length=1024**2)
        with gzip.open(compressed, "rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != csv_hash:
                raise ValueError("The compressed CSV does not match the verified CSV")
        packed_hash = sha(packed)
        if not accepted_names and old_packed_hash and packed_hash != old_packed_hash:
            raise ValueError("Expected the identical packed v2 release but got a different SHA-256")
        report = {"rows": len(pred), "queries": len(reference.sizes), "top_indices": len(actual),
                  "queries_with_changed_top1_vs_v2": int(changed[reference.top_starts].sum()),
                  "queries_with_changed_top10_order_vs_v2": int(np.logical_or.reduceat(changed, reference.top_starts).sum()),
                  "test_fingerprint": reference.fingerprint, "csv_sha256": csv_hash, "csv_gz_sha256": sha(compressed),
                  "packed_bytes": packed.stat().st_size, "packed_sha256": packed_hash, "v2_packed_sha256": old_packed_hash,
                  "identical_to_v2_packed": packed_hash == old_packed_hash if old_packed_hash else None,
                  "v2_manifest_hash": manifest_hash, "accepted": accepted_names}
        ensemble.write_json(stage / "export.json", report)
        for name in ("submission.csv", "submission.csv.gz", "submission-top10.txt", "export.json"):
            (stage / name).replace(output / name)
    return report


def export():
    accepted, manifest_hash = release_selection()
    previous = ROOT / "v2/frozen/export.json"
    if not previous.exists():
        previous = ROOT / "results_v2/export.json"
    old_hash = json.loads(previous.read_text())["packed_sha256"]
    report = export_files(ROOT / "data", OUTPUT,
                          np.load(V3 / "final_test.npy", mmap_mode="r"),
                          np.load(V3 / "baseline_test.npy", mmap_mode="r"),
                          [step["name"] for step in accepted], manifest_hash, old_hash)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit", "export"])
    command = parser.parse_args().command
    if command == "audit":
        audit()
    else:
        export()
