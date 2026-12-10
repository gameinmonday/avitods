"""Use the most discriminative nonnumeric word of a search to refine V12."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, blend_scores, group_starts, paired_delta
from v9.pctr_gate import references
from v12.text_margin import predict as model_number_scores

OUT = ROOT / "results_v16/rare_term"
TOKEN = re.compile(r"[a-zа-я0-9]+")
STOP = frozenset("для под при без или на за из над по в от все б у и не это про новый новая новые москва купить".split())
SPEC = {
    "lexical_units": "Lowercase; ё→е; maximal [a-zа-я0-9]+ runs; entire alphabetic words of length >=3; no stemming, transliteration or substring matches.",
    "stop_words": sorted(STOP),
    "rare_word": "Select one word present in >=2 titles and between 2% and 40% of titles inclusive. Minimum document frequency wins, with ties in original query word order.",
    "common_word": "Another word of the original query present in >=50% of candidate titles.",
    "scope": "A competing candidate must match a common word while missing the selected rare word. Reward titles containing that rare word and at least one common word.",
    "bonus": 0.075,
    "gap_temperature": 0.4,
    "gap": "Difference to the previous V12 score, ranking by score then lexical item_id. First candidate gets zero bonus.",
    "validation": "One frozen formula without training or selection. Existing retrospective five days, original V12/99:1 predictions, exact linear-gain NDCG@10.",
}


@lru_cache(maxsize=60000)
def words(text):
    runs = TOKEN.findall(text.lower().replace("ё", "е"))
    return tuple(dict.fromkeys(t for t in runs if len(t) >= 3 and t.isalpha() and t not in STOP))


def marked_titles(query, titles):
    query_order = words(query)
    if len(query_order) < 2:
        return False
    requested = set(query_order)
    found = [requested.intersection(words(title)) for title in titles]
    counts = Counter(token for matches in found for token in matches)
    n = len(titles)
    common = {token for token, count in counts.items() if 2 * count >= n}
    if not common:
        return False
    rare = [t for t in query_order if counts[t] >= 2 and 2*n <= 100*counts[t] <= 40*n]
    if not rare:
        return False
    modifier = min(rare, key=counts.__getitem__)
    if not any((common & f) and modifier not in f for f in found):
        return False
    return [modifier in f and not common.isdisjoint(f) for f in found]


def input_flags(part):
    group = np.load(ROOT/f"cache/g_{part}.npy", mmap_mode="r")
    stops = iter(np.r_[group_starts(group)[1:], len(group)])
    flags = np.zeros(len(group), dtype=bool)
    def records():
        cols = ["search_id", "query", "title"]
        for batch in pd.read_csv(ROOT/f"data/{part}.csv.gz", usecols=cols, dtype=str,
                                 keep_default_na=False, chunksize=50000):
            yield from batch[cols].itertuples(index=False, name=None)
    start = 0
    for _, rows in itertools.groupby(records(), key=lambda row: row[0]):
        data = list(rows)
        stop = start + len(data)
        if stop != next(stops):
            raise ValueError(f"{part} cached search boundary differs at raw row {stop}")
        flags[start:stop] = marked_titles(data[0][1], [row[2] for row in data])
        start = stop
    if start != len(group):
        raise ValueError(f"Incomplete {part} input")
    return flags


def predict(group, item, v12, flags):
    order = np.lexsort((item, -v12, group))
    sorted_group = group[order]
    sorted_score = v12[order]
    gap = np.full(len(v12), np.inf)
    gap[order[1:]] = np.where(sorted_group[1:] == sorted_group[:-1],
                              sorted_score[:-1] - sorted_score[1:], np.inf)
    return v12 + SPEC["bonus"] * flags * np.exp(-gap/SPEC["gap_temperature"])


def base(group, item, v3, tiny, phrase):
    blend = blend_scores(group, v3, tiny, .01)
    return blend, model_number_scores(group, item, blend, phrase)


def summary(frame):
    return {"n": len(frame),
            **{name: float(frame[name].mean()) for name in ("blend99", "v12", "candidate")},
            "vs_blend99": paired_delta(frame.candidate, frame.blend99),
            "vs_v12": paired_delta(frame.candidate, frame.v12),
            "marked_query_count": int(frame.marked.sum()),
            "changed_ndcg_count": int((frame.candidate != frame.v12).sum())}


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    frozen = OUT / "choice.json"
    expected_spec = json.dumps(SPEC, ensure_ascii=False, indent=2) + "\n"
    if frozen.exists() and frozen.read_text() != expected_spec:
        raise ValueError("Frozen formula differs from current code")
    if not frozen.exists():
        frozen.write_text(expected_spec)
    flags = input_flags("train")
    day_ids = np.load(ROOT/"cache/day_train.npy", mmap_mode="r")
    phrase = np.load(ROOT/"results_v9/text/phrase_train.npy", mmap_mode="r")
    check = pd.read_csv(ROOT/"results_v12/text_margin/per_query.csv.gz",
                        usecols=["day", "query_index", "candidate", "blend99"])
    frames = []
    for day in range(5):
        group, item, y, v3, tiny, _, fold = references(day)
        take = day_ids == day
        flagged = flags[take]
        blend, v12 = base(group, item, v3, tiny, phrase[take])
        rank = predict(group, item, v12, flagged)
        m = PreparedNDCG(group, item, y)
        good = m.ideal > 0
        frame = pd.DataFrame({"day": day, "query_index": m.group_ids[good],
                              "blend99": m.per_query(blend)[good], "v12": m.per_query(v12)[good],
                              "candidate": m.per_query(rank)[good],
                              "marked": np.logical_or.reduceat(flagged, m.starts)[good],
                              "fold": fold[m.starts][good] if fold is not None else -1})
        ref = check[check.day == day].set_index("query_index").loc[frame.query_index]
        np.testing.assert_allclose(frame[["blend99", "v12"]], ref[["blend99", "candidate"]], atol=1e-14, rtol=0)
        frames.append(frame)
        print(day, summary(frame), flush=True)
    all_days = pd.concat(frames, ignore_index=True)
    all_days.to_csv(OUT/"per_query.csv.gz", index=False, float_format="%.17g")
    report = {"frozen_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(),
              "days": {str(i): summary(frame) for i, frame in enumerate(frames)},
              "day3_folds": {str(int(k)): summary(f) for k, f in frames[3].groupby("fold")},
              "early": summary(all_days[all_days.day <= 2]),
              "days1_4": summary(all_days[all_days.day >= 1]), "all": summary(all_days)}
    (OUT/"report.json").write_text(json.dumps(report, indent=2))
    print("All days", report["all"], flush=True)


def test_output(target):
    group, item, _, v3, tiny, _, _ = references("test")
    phrase = np.load(ROOT/"results_v9/text/phrase_test.npy", mmap_mode="r")
    _, v12 = base(group, item, v3, tiny, phrase)
    np.save(target, predict(group, item, v12, input_flags("test")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--test-output", type=Path)
    args = cli.parse_args()
    if args.test_output:
        test_output(args.test_output)
    else:
        run()
