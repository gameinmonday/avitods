"""A fixed discount for nearly identical listings already represented above."""
import argparse
import json
from pathlib import Path
import sys
import unicodedata

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, blend_scores, group_starts, paired_delta
from v9.pctr_gate import references
from v12.text_margin import predict as model_number_scores

OUT = ROOT / "results_v15/duplicates"
SPEC = {
    "rule": "Lower a listing if a higher-ranked listing in the same search has the same normalized full title and location, and its price is within 5%.",
    "max_log_price_ratio": float(np.log(1.05)),
    "penalty": 0.075,
    "maximum_anchor_rank": 15,
    "minimum_title_tokens": 2,
    "protocol": "One fixed formula on the same five historical days. No training or label use in prediction.",
}


def normalize(title):
    title = unicodedata.normalize("NFKC", title).casefold().replace("ё", "е")
    return " ".join("".join(c if c.isalnum() or c == "+" else " " for c in title).split())


def inputs(part, n):
    raw = pd.read_csv(ROOT / "data" / f"{part}.csv.gz", usecols=["title", "price", "location_id"],
                      dtype={"title": "string", "location_id": "string", "price": "float64"})
    if len(raw) != n:
        raise ValueError(f"{part} columns are out of alignment")
    titles = raw.title.fillna("").map(normalize)
    good_title = titles.str.count(" ") >= SPEC["minimum_title_tokens"] - 1
    keys = pd.MultiIndex.from_arrays([titles, raw.location_id.fillna("")])
    code, _ = pd.factorize(keys, sort=False)
    price = raw.price.to_numpy()
    valid = good_title.to_numpy() & raw.location_id.notna().to_numpy() & np.isfinite(price) & (price > 0)
    return code, np.log(np.where(valid, price, 1)), valid


def predict(group, item, anchor, code, ln_price, valid):
    order = np.lexsort((item, -anchor, group))
    slots = group_starts(group)
    ends = np.r_[slots[1:], len(group)]
    penalty = np.zeros(len(group), dtype=np.float64)
    for begin, end in zip(slots, ends):
        best = order[begin:min(end, begin + SPEC["maximum_anchor_rank"])]
        best = best[valid[best]]
        visited = {}
        for row in best:
            key = code[row]
            price = ln_price[row]
            higher = visited.setdefault(key, [])
            if any(abs(price - other) <= SPEC["max_log_price_ratio"] for other in higher):
                penalty[row] = SPEC["penalty"]
                continue
            higher.append(price)
    return anchor - penalty, penalty > 0


def summarize(frame):
    names = ("v3", "blend99", "v12", "candidate")
    return {"n": len(frame),
            **{name: float(frame[name].mean()) for name in names},
            "vs_v12": paired_delta(frame.candidate, frame.v12),
            "vs_blend99": paired_delta(frame.candidate, frame.blend99),
            "affected_queries": int(np.count_nonzero(frame.candidate != frame.v12))}


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "choice.json").write_text(json.dumps(SPEC, indent=2))
    day_ids = np.load(ROOT / "cache/day_train.npy", mmap_mode="r")
    phrase = np.load(ROOT / "results_v9/text/phrase_train.npy", mmap_mode="r")
    covariates = inputs("train", len(day_ids))
    expected = pd.read_csv(ROOT / "results_v12/text_margin/per_query.csv.gz",
                           usecols=["day", "query_index", "candidate", "blend99"])
    results = []
    flagged = {}
    for day in range(5):
        group, item, y, v3, tiny, _, _ = references(day)
        mask = day_ids == day
        anchor = blend_scores(group, v3, tiny, .01)
        v12 = model_number_scores(group, item, anchor, phrase[mask])
        score, changed = predict(group, item, v12, *(c[mask] for c in covariates))
        metric = PreparedNDCG(group, item, y)
        keep = metric.ideal > 0
        frame = pd.DataFrame({"day": day, "query_index": metric.group_ids[keep],
                              "v3": metric.per_query(v3)[keep], "blend99": metric.per_query(anchor)[keep],
                              "v12": metric.per_query(v12)[keep], "candidate": metric.per_query(score)[keep]})
        expected_day = expected[expected.day == day].set_index("query_index").loc[frame.query_index]
        np.testing.assert_allclose(frame["v12"], expected_day["candidate"], atol=1e-14, rtol=0)
        np.testing.assert_allclose(frame["blend99"], expected_day["blend99"], atol=1e-14, rtol=0)
        flagged[str(day)] = int(changed.sum())
        results.append(frame)
        print(day, flagged[str(day)], summarize(frame)["vs_v12"], flush=True)
    pooled = pd.concat(results, ignore_index=True)
    pooled.to_csv(OUT / "per_query.csv.gz", index=False, float_format="%.17g")
    doc = {"days": {str(day): summarize(chunk) for day, chunk in enumerate(results)},
           "all": summarize(pooled), "days1_4": summarize(pooled[pooled.day > 0]), "flagged": flagged}
    (OUT / "report.json").write_text(json.dumps(doc, indent=2))
    print("Pooled", doc["all"], flush=True)


def test(target):
    from v9.text_features import prepare
    path = ROOT / "results_v9/text/phrase_test.npy"
    if not path.is_file():
        prepare("test")
    group, item, _, v3, tiny, _, _ = references("test")
    anchor = blend_scores(group, v3, tiny, .01)
    v12 = model_number_scores(group, item, anchor, np.load(path, mmap_mode="r"))
    score, _ = predict(group, item, v12, *inputs("test", len(group)))
    np.save(target, score)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--test-output", type=Path)
    args = cli.parse_args()
    test(args.test_output) if args.test_output else run()
