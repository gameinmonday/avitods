"""Verify the frozen sources, model receipts and aggregate arithmetic without private rows."""
import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def path(v, name):
    p = ROOT / f"results_v{v}" / name
    return p if p.exists() else ROOT / f"v{v}/reference" / name


def data(v, name):
    return json.loads(path(v, name).read_text())


def rows(v, name):
    with path(v, name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def check(a, b):
    assert math.isclose(float(a), float(b), abs_tol=2e-14, rel_tol=0), (a, b)


def verify_models(design, receipt):
    pairs = {(len(row["history"]), row["day"]) for row in design["splits"]}
    assert pairs == {(1, 2), (1, 3), (2, 3), (1, 4), (2, 4), (3, 4)}
    for row in design["splits"]:
        days = row["history"] + row["skipped"]
        assert row["skipped"] and days == list(range(row["day"]))
    counts = data(235, "audit/train.json")["days"]
    assert len(receipt["attention"]) == 9
    for h in (1, 2, 3):
        dates = [d for fit, d in pairs if fit == h]
        for seed in design["seeds"]:
            key = f"augment_{seed}_h{h}"
            rec = receipt["attention"][key]
            assert rec["seed"] == seed and rec["fit"] == h and rec["refit"] == (h == 2)
            source = data(253, f"fit/{key}.json")
            assert source["hashes"] == rec["verification"]
            assert source["training"]["params"]["until"] == h
            assert set(rec["forecasts"]) == set(map(str, dates))
            for d in dates:
                assert rec["forecasts"][str(d)]["rows"] == counts[str(d)]["rows"]
            if h != 2:
                assert rec["forecasts"]["4"]["logits_sha256"] == source["hashes"][key+"_4.npy"]
        models = set()
        for day in dates + ([2] if h == 2 else []):
            entry = receipt["contacts"][f"{h}_{day}"]
            assert entry["fit"] == h and entry["day"] == day
            assert entry["inputs"] == sum(counts[str(k)]["rows"] for k in range(h))
            assert entry["queries"] == sum(counts[str(k)]["queries"] for k in range(h))
            assert len(set(entry["weights"])) == 3
            models.add(tuple(entry["weights"]))
            err = entry["max_error_against_archive"]
            if (h, day) in {(2, 2), (1, 4), (3, 4)}:
                assert 0. <= err <= 2.02e-5
            else:
                assert err is None
        assert len(models) == 1
    assert receipt["original_controls"] == {"1_4": 6397, "3_4": 6397}
    for h, day in pairs:
        motion = receipt["motion"][f"{h}_{day}"]
        assert 0 <= motion["accepted"] <= motion["proposed"] <= motion["n"]
        assert motion["n"] == counts[str(day)]["queries"]


def key(row):
    return row["fit"], row["day"], row["skipped"]


def verify_tables(design):
    ref = {key(v): v for v in rows(259, "summary.csv")}
    scores = {key(v): v for v in rows(266, "summary.csv")}
    paired = rows(266, "effects.csv")
    methods = set(map(tuple, design["comparisons"]))
    assert len(methods) == 7 and len(paired) == 56
    assert len(scores) == 8 and scores.keys() == ref.keys()
    for tag, values in scores.items():
        check(values["combined"], ref[tag]["combined"])
        assert int(values["n"]) == int(ref[tag]["n"])
        tests = {(r["model"], r["reference"]): r for r in paired if key(r) == tag}
        assert tests.keys() == methods
        for (model, base), row in tests.items():
            assert values["n"] == row["n"]
            check(row["delta"], float(values[model]) - float(values[base]))
            check(row["delta"], float(row["open_delta"]) + float(row["contact_delta"]))
            assert float(row["low95"]) <= float(row["delta"]) <= float(row["high95"])
            assert int(row["wins"]) + int(row["losses"]) <= int(row["changed"]) <= int(row["n"])
            assert float(row["omit_five"]) <= float(row["omit_best"]) <= float(row["delta"])
            check(row["share_up"], int(row["up"]) / int(row["contacts"]))
            check(row["share_down"], int(row["down"]) / int(row["contacts"]))
            check(row["share_moved"], float(row["share_up"]) + float(row["share_down"]))
            if tag[0] == "rolling":
                parts = [v for v in paired if v["model"] == model and v["reference"] == base
                         and v["fit"] != "rolling" and v["skipped"] == tag[2]]
                assert len({v["day"] for v in parts}) == len(parts)
                for field in ("n", "wins", "losses", "open_slots", "contact_slots", "contacts",
                              "up", "down", "changed", "leader", "membership"):
                    check(row[field], sum(int(v[field]) for v in parts))
                for field in ("delta", "open_delta", "contact_delta"):
                    check(row[field], sum(float(v[field]) * int(v["n"]) for v in parts) / int(row["n"]))
        for first, middle, last in (("combined", "random", "allow"), ("combined", "review", "allow"),
                                    ("review", "joint", "allow")):
            for field in ("delta", "open_delta", "contact_delta", "open_slots", "contact_slots", "weighted"):
                check(tests[last, first][field],
                      float(tests[last, middle][field]) + float(tests[middle, first][field]))


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    design, receipt = data(266, "frozen.json"), data(266, "receipt.json")
    assert receipt["frozen"] == sha(path(266, "frozen.json"))
    assert design["baseline_sha256"] == sha(path(259, "receipt.json"))
    for source, digest in design["source"].items():
        assert sha(ROOT / source) == digest, source
    for name, digest in receipt["outputs"].items():
        assert sha(path(266, name)) == digest, name
    verify_models(design, receipt)
    verify_tables(design)
    print("V266 verified, 6 date pairs, 2 within-gap summaries and 56 paired comparisons")


if __name__ == "__main__":
    main()
