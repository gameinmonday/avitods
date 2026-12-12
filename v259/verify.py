"""Verify the public aggregate tables with Python's standard library only."""
import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPLITS = {(1, 2), (1, 3), (2, 3), (1, 4), (2, 4), (3, 4)}


def locate(version, filename):
    p = ROOT / f"results_v{version}" / filename
    return p if p.exists() else ROOT / f"v{version}/reference" / filename


def rows(version, filename):
    with locate(version, filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row["fit"], row["day"], int(row["skipped"])


def check(a, b):
    assert math.isclose(float(a), float(b), abs_tol=2e-14, rel_tol=0), (a, b)


def main():
    if not __debug__:
        raise RuntimeError("Run verification with Python assertions enabled")
    meta = json.loads(locate(259, "receipt.json").read_text())
    for path, digest in meta["source"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    for path, digest in meta["outputs"].items():
        assert hashlib.sha256(locate(259, path).read_bytes()).hexdigest() == digest, path
    data = json.loads(locate(235, "audit/train.json").read_text())
    assert meta["penalty_sha256"] == data["f8_sha256"]["penalty"]
    records = meta["archives"]
    assert len(records) == 6 and {(r["fit"], r["day"]) for r in records} == SPLITS
    for rec in records:
        h, day = rec["fit"], rec["day"]
        assert rec["history_rows"] == sum(data["days"][str(d)]["rows"] for d in range(h))
        assert rec["target_rows"] == data["days"][str(day)]["rows"]
        assert rec["skipped"] == day-h and day-h >= 1
        if (h, day) in {(3, 4), (1, 4)}:
            path = "peers/4.json" if h == 3 else "peers/gap.json"
            previous = json.loads(locate(240, path).read_text())
            assert previous["sha"] == rec["features_sha256"]
            assert previous["reference_listings"] == [rec["archive_listings"]]

    baseline = {key(v): v for v in rows(224, "checks/summary.csv")}
    scores = {key(v): v for v in rows(259, "summary.csv")}
    paired = rows(259, "effects.csv")
    assert scores.keys() == baseline.keys() and len(scores) == 8 and len(paired) == 40
    for tag, values in scores.items():
        for field in ("n", "memory", "v3"):
            check(values[field], baseline[tag][field])
        effects = {(r["model"], r["reference"]): r for r in paired if key(r) == tag}
        assert len(effects) == 5
        for (model, reference), r in effects.items():
            assert r["n"] == values["n"]
            check(r["delta"], float(values[model]) - float(values[reference]))
            check(r["delta"], float(r["contact_delta"]) + float(r["open_delta"]))
            assert float(r["low95"]) <= float(r["delta"]) <= float(r["high95"])
            assert int(r["wins"]) + int(r["losses"]) <= int(r["changed"]) <= int(r["n"])
            if tag[0] == "rolling":
                parts = [v for v in paired if v["model"] == model and v["reference"] == reference
                         and v["fit"] != "rolling" and int(v["skipped"]) == tag[2]]
                for field in ("n", "wins", "losses", "contact_slots", "open_slots", "changed",
                              "up", "down", "membership", "leader"):
                    check(r[field], sum(int(v[field]) for v in parts))
                for field in ("delta", "open_delta", "contact_delta"):
                    check(r[field], sum(float(v[field]) * int(v["n"]) for v in parts) / int(r["n"]))
        first = effects["demand", "memory"]
        assert all(int(first[f]) == 0 for f in ("open_slots", "contact_slots", "leader", "membership"))
        second = effects["combined", "demand"]
        total = effects["combined", "memory"]
        for f in ("delta", "open_delta", "contact_delta", "open_slots", "contact_slots", "weighted"):
            check(total[f], float(first[f]) + float(second[f]))
        check(values["interaction"], float(second["delta"]) - float(effects["solo", "memory"]["delta"]))
    print("V259 verified: 6 date pairs, 2 within-gap summaries and 40 contrasts")


if __name__ == "__main__":
    main()
