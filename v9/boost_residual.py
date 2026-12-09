"""Chronological LambdaRank residual on the fixed 99% V3 and 1% tiny blend."""
import argparse
from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, group_starts, paired_delta, standardize_by_query
from v8.data import COMPONENTS, load_split

OUT = ROOT / "results_v9/boost"
FEATURES = [*COMPONENTS, "tiny_z", "v3_percentile", "hard16_minus_v2_z", "v2_component_spread"]
TRAIN_DAYS = {"0": [], "1": [0], "2": [0, 1], "3": [0, 1, 2], "4": [0, 1, 2],
              "test": [0, 1, 2, 4]}
PARAMETERS = dict(objective="lambdarank", metric="None", label_gain=[0, 1, 2, 3],
                  lambdarank_truncation_level=12, lambdarank_norm=True,
                  num_leaves=7, learning_rate=.04, lambda_l2=35, min_data_in_leaf=450,
                  max_bin=127, feature_fraction=1., bagging_fraction=1., seed=3491,
                  force_col_wise=True, deterministic=True, num_threads=1, verbosity=-1)
ROUNDS = 70
RESIDUAL_SHARE = .35
ANCHOR_SHARE_TINY = .01


def tiny_score(split, rows):
    if split in ("0", "1"):
        folder = ROOT / "results_all_days/input" / f"day{split}"
        original = np.load(folder / "rows.npy", mmap_mode="r")
        order = np.argsort(original, kind="stable")
        np.testing.assert_array_equal(original[order], rows)
        return np.load(folder / "tiny.npy", mmap_mode="r")[order]
    if split in ("3", "4"):
        validation = np.flatnonzero(np.load(ROOT / "cache/valid_mask.npy", mmap_mode="r"))
        pos = np.searchsorted(validation, rows)
        np.testing.assert_array_equal(validation[pos], rows)
        return np.load(ROOT / "v6/tiny/pred_valid.npy", mmap_mode="r")[pos]
    stage = "early" if split == "2" else "test"
    return np.load(ROOT / "v6/tiny" / f"pred_{stage}.npy", mmap_mode="r")


@dataclass
class Scores:
    x: np.ndarray
    anchor: np.ndarray
    original: np.ndarray
    group: np.ndarray
    item: np.ndarray
    rows: np.ndarray
    labels: np.ndarray | None


def features(day, labels=False):
    key = str(day)
    d = load_split(key, labels=labels)
    tiny = standardize_by_query(d.group, tiny_score(key, d.rows))
    anchor = (1 - ANCHOR_SHARE_TINY) * standardize_by_query(d.group, d.incumbent) + ANCHOR_SHARE_TINY * tiny
    x = np.empty((len(anchor), len(FEATURES)), dtype=np.float32)
    x[:, :8] = d.z
    x[:, 8] = tiny
    x[:, 9] = pd.Series(d.incumbent).groupby(d.group, sort=False).rank(method="average", pct=True)
    x[:, 10] = d.z[:, 7] - standardize_by_query(d.group, d.baseline)
    x[:, 11] = np.std(d.z[:, :7], axis=1)
    if not np.isfinite(x).all():
        raise ValueError(f"{day}: nonfinite features")
    return Scores(x, anchor, d.incumbent, d.group, d.item, d.rows, d.y)


def audit_recipe():
    return dict(feature_names=FEATURES, anchor_tiny_share=ANCHOR_SHARE_TINY, rounds=ROUNDS,
                residual_share=RESIDUAL_SHARE, params=PARAMETERS, train_days=TRAIN_DAYS,
                choice="One fixed configuration, no early stopping or validation tuning",
                formula="(1 - .01)*z(V3) + .01*z(tiny) + .35*raw 70-tree LambdaRank residual",
                day0="Only the fixed anchor; no meta-model trained on the outer query halves",
                day3="Original seven components and matched fold-specific hard16 and V2/V3 anchor",
                day4="Reuse the exact model trained for day 3; frozen days 0-2 only",
                contacts="Secondary descriptive metric on all eligible queries with at least one target=3")


def freeze():
    OUT.mkdir(exist_ok=True, parents=True)
    spec = OUT / "recipe.json"
    frozen = audit_recipe()
    if spec.exists() and json.loads(spec.read_text()) != frozen:
        raise ValueError("Frozen experiment configuration already exists and differs")
    if not spec.exists():
        spec.write_text(json.dumps(frozen, indent=2) + "\n")
    return hashlib.sha256(spec.read_bytes()).hexdigest()


def fit(days):
    feature_blocks, gains, qsize, priors = [], [], [], []
    for day in days:
        s = features(day, labels=True)
        starts = group_starts(s.group)
        sizes = np.diff(np.r_[starts, len(s.group)])
        active = np.maximum.reduceat(s.labels, starts) > 0
        mask = np.repeat(active, sizes)
        feature_blocks.append(s.x[mask])
        gains.append(s.labels[mask])
        qsize.append(sizes[active].astype(np.int32))
        priors.append(s.anchor[mask])
        del s
    x, y = np.concatenate(feature_blocks), np.concatenate(gains)
    groups, margins = np.concatenate(qsize), np.concatenate(priors)
    del feature_blocks, gains, qsize, priors
    data = lgb.Dataset(x, label=y, group=groups, init_score=margins, feature_name=FEATURES,
                       params=PARAMETERS)
    model = lgb.train(PARAMETERS, data, num_boost_round=ROUNDS)
    print("trained", days, len(x), len(groups), flush=True)
    return model


def model_file(days):
    return OUT / ("model_days_" + "-".join(map(str, days)) + ".txt")


def predict(day):
    code = freeze()
    days = TRAIN_DAYS[str(day)]
    model = None
    if days:
        path = model_file(days)
        if path.exists():
            model = lgb.Booster(model_file=str(path))
        else:
            model = fit(days)
            temp = path.with_suffix(".temporary")
            model.save_model(str(temp))
            temp.replace(path)
        gc.collect()
    s = features(day)
    pred = s.anchor.copy()
    if model is not None:
        pred += RESIDUAL_SHARE * model.predict(s.x, raw_score=True, num_threads=1)
    if not np.isfinite(pred).all():
        raise ValueError(f"{day}: nonfinite prediction")
    name = "test" if str(day) == "test" else f"day{day}"
    np.save(OUT / f"pred_{name}.npy", pred)
    np.save(OUT / f"rows_{name}.npy", s.rows)
    print("predicted", day, len(pred), "frozen", code, flush=True)


def check(day):
    pred = np.load(OUT / f"pred_day{day}.npy", mmap_mode="r")
    s = features(day, labels=True)
    np.testing.assert_array_equal(s.rows, np.load(OUT / f"rows_day{day}.npy", mmap_mode="r"))
    metric = PreparedNDCG(s.group, s.item, s.labels)
    eligible = metric.ideal > 0
    contacts = np.add.reduceat(s.labels == 3, metric.starts, dtype=np.int32)
    out = pd.DataFrame({"day": day, "query_index": metric.group_ids[eligible],
                        "contacts": contacts[eligible],
                        "v3": metric.per_query(s.original)[eligible],
                        "anchor": metric.per_query(s.anchor)[eligible],
                        "candidate": metric.per_query(pred)[eligible]})
    ref = json.loads((ROOT / "results_all_days/report.json").read_text())["days"][str(day)]["ndcg"]
    np.testing.assert_allclose([out.v3.mean(), out.anchor.mean()],
                               [ref["v3"], ref["blend_1pct"]], rtol=0, atol=1e-14)
    out.to_csv(OUT / f"queries_day{day}.csv.gz", index=False, float_format="%.17g")
    return out


def summary(df):
    return {"eligible": len(df), "contact_queries": int((df.contacts > 0).sum()),
            "v3": float(df.v3.mean()), "anchor": float(df.anchor.mean()),
            "candidate": float(df.candidate.mean()),
            "vs_v3": paired_delta(df.candidate, df.v3),
            "vs_anchor": paired_delta(df.candidate, df.anchor),
            "positive_queries": int((df.candidate > df.anchor).sum()),
            "negative_queries": int((df.candidate < df.anchor).sum()),
            "tied_queries": int((df.candidate == df.anchor).sum()),
            "contact_candidate": float(df.loc[df.contacts > 0, "candidate"].mean()),
            "contact_anchor": float(df.loc[df.contacts > 0, "anchor"].mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "development", "audit", "test"))
    a = parser.parse_args()
    digest = freeze()
    if a.stage == "freeze":
        print(digest, flush=True)
        return
    if a.stage == "test":
        predict("test")
        return
    if a.stage == "development":
        reports = {}
        for day in range(4):
            predict(day)
            reports[str(day)] = summary(check(day))
            print(day, reports[str(day)], flush=True)
        (OUT / "development.json").write_text(json.dumps(reports, indent=2) + "\n")
        return
    if not (OUT / "development.json").exists():
        raise ValueError("Run fixed prequential development days before the last-day audit")
    predict(4)
    check(4)
    daily = [pd.read_csv(OUT / f"queries_day{day}.csv.gz", float_precision="round_trip")
             for day in range(5)]
    report = {"recipe_sha256": digest, "days": {str(day): summary(q) for day, q in enumerate(daily)},
              "pooled_days_0_4": summary(pd.concat(daily, ignore_index=True)),
              "pooled_days_1_4": summary(pd.concat(daily[1:], ignore_index=True))}
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
