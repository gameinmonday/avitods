"""Compare the locked ensemble to the paired V3 prediction for every labeled day."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, paired_delta
from v8.data import load_split
from v8.tune import predict


def summarize(rows, label, phase):
    old = rows.v3.to_numpy()
    new = rows.v8.to_numpy()
    delta = paired_delta(new, old)
    return {
        "period": label, "role": phase, "eligible": len(rows),
        "v3": old.mean(), "v8": new.mean(), "delta": delta["mean"],
        "relative_pct": 100 * (new.mean() / old.mean() - 1),
        "ci_low": delta["ci95"][0], "ci_high": delta["ci95"][1],
        "queries_up": int((new > old + 1e-14).sum()),
        "queries_down": int((new < old - 1e-14).sum()),
    }


def compare(recipe, reference, output):
    stages = ["подбор весов, две половины дня", "подбор весов",
              "подбор весов", "выбор финалиста", "финальная проверка"]
    score_dir = output / "scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    daily, frames = [], []
    for day, role in enumerate(stages):
        split = load_split(day, labels=True)
        scores = predict(split, recipe)
        assert np.isfinite(scores).all() and scores.shape == split.group.shape
        if not np.all(np.diff(split.rows) > 0):
            raise ValueError(f"Day {day}: unexpected physical row order")
        np.save(score_dir / f"day{day}.npy", scores)
        metric = PreparedNDCG(split.group, split.item, split.y)
        eligible = metric.ideal > 0
        frame = pd.DataFrame({
            "day": day, "query_index": metric.group_ids[eligible],
            "v3": metric.per_query(split.incumbent)[eligible],
            "v8": metric.per_query(scores)[eligible]})
        expected = reference.loc[reference.day == day]
        frame = frame.merge(expected, on=["day", "query_index"], how="outer",
                            validate="one_to_one", indicator=True, suffixes=("", "_ref"))
        if (frame._merge != "both").any():
            raise ValueError(f"Day {day}: eligible queries differ from the raw-key audit")
        if "v3_ref" in frame:
            np.testing.assert_allclose(frame.v3, frame.v3_ref, rtol=0, atol=1e-14)
        frame = frame[["search_id", "query_index", "day", "v3", "v8"]]
        frame["delta"] = frame.v8 - frame.v3
        frames.append(frame)
        daily.append(summarize(frame, f"День {day}", role))
    all_rows = pd.concat(frames, ignore_index=True)
    if all_rows.search_id.duplicated().any() or len(all_rows) != len(reference):
        raise ValueError("Duplicate or missing original search ID")
    all_rows.to_csv(output/"per_query.csv.gz", index=False, float_format="%.17g")
    for start, stop, role in ((0, 2, "подбор весов"), (1, 4, "без внутридневного разбиения"),
                              (0, 4, "все размеченные выдачи")):
        subset = all_rows[all_rows.day.between(start, stop)]
        daily.append(summarize(subset, f"Дни {start}–{stop}", role))
    table = pd.DataFrame(daily)
    names = {
        "period": "Период", "role": "Роль в эксперименте", "eligible": "Выдач с действиями",
        "v3": "NDCG@10 V3", "v8": "NDCG@10 V8", "delta": "Разница V8 минус V3",
        "relative_pct": "Изменение к V3, %", "ci_low": "Нижняя граница 95%",
        "ci_high": "Верхняя граница 95%", "queries_up": "Выдач с ростом NDCG",
        "queries_down": "Выдач со снижением NDCG",
    }
    table.rename(columns=names).to_csv(output/"five_days.csv", sep=";", decimal=",",
                                       encoding="utf-8-sig", index=False, float_format="%.10f")
    return daily


def reference_queries(path):
    if path is not None:
        return pd.read_csv(path, usecols=["query_index", "search_id", "day", "v3"],
                           dtype={"search_id": str}, float_precision="round_trip")
    train = pd.read_csv(ROOT/"data/train.csv.gz", usecols=["search_id", "day", "target"],
                        dtype={"search_id": "string", "day": "int8", "target": "int8"},
                        keep_default_na=False)
    train["query_index"] = pd.factorize(train.search_id, sort=False)[0]
    return train.loc[train.target > 0, ["query_index", "search_id", "day"]].drop_duplicates()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Optional earlier per-query V3 audit for an extra cross-check")
    parser.add_argument("--out", type=Path, default=ROOT/"results_v8")
    args = parser.parse_args()
    lock = json.loads(args.frozen.read_text())
    reference = reference_queries(args.reference)
    results = compare(lock["recipe"], reference, args.out)
    report = {"selection_sha256": hashlib.sha256(args.frozen.read_bytes()).hexdigest(),
              "recipe": lock["recipe"], "results": results}
    (args.out/"comparison.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(pd.DataFrame(results).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
