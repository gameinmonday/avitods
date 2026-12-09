"""Honest, randomized Poisson forest for query-normalized gain relative to a lexical/pCTR prior."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from sklearn.tree import ExtraTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "v5" / "forest"
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, blend_scores, group_starts, paired_delta
from v2.additive_prior import AdditivePrior
from v3.shortlist import Reader, BLOCKS, cal_prior

# Label-derived aggregate features are excluded; leaf-estimation outcomes cannot
# flow back to the partition-building queries via past target aggregates.
BLOCKS = {k: list(v) for k, v in BLOCKS.items() if k != "history"}
EXTRA = {
    "base": ["location_id_share", "location_id_nunique", "location_id_is_modal", "location_pctr_pct",
             "pctr_below_best", "price_share", "price_is_modal", "price_group_median", "item_age_days_group_median",
             "user_logcat_views_7d", "user_logcat_views_7d_any_fraction"],
    "text": ["txt_trigram_jaccard", "txt_contains_flat_query", "txt_all_query_words", "txt_title_stock_delivery"],
    "context": ["ctx_peer_term_frequency", "ctx_peer_term_price_distance"],
    "history_context": ["pctr_gap_to_more_affordable_matches", "viewed_recency_title_similarity",
                        "viewed_same_logcat_affinity", "pctr_query_price_slope"],
}
for block, names in EXTRA.items():
    BLOCKS[block] = list(dict.fromkeys([*BLOCKS[block], *names]))
NAMES = [name for cols in BLOCKS.values() for name in cols]
TREES = 32
PSEUDO_ACTIONS = 16.0
SEED = 817419


def array(root, name):
    return np.load(root / "cache" / (name + ".npy"), mmap_mode="r")


def features(reader, rows):
    x = np.empty((len(rows), len(NAMES)), dtype=np.float32)
    col = 0
    for block, names in BLOCKS.items():
        x[:, col:col + len(names)] = reader.read(block, rows, names)
        col += len(names)
    return x


def prior_inputs(x):
    def col(name, default=0.0):
        return np.nan_to_num(x[:, NAMES.index(name)], nan=default)
    p = col("pctr", .07).clip(.001, .99)
    return np.column_stack((
        np.log(p), col("pctr_z").clip(-4, 5), col("pctr_pct", .5),
        col("txt_idf_prefix_query_coverage_pct", .5), col("txt_trigram_jaccard_pct", .5),
        col("navec_pool_pct", .5), col("navec_maxsim_pct", .5),
        np.log1p(col("user_item_views_7d").clip(0, 100)),
    )).astype(np.float64)


class Bins:
    """Train-only quantile bins make random thresholds useful on long-tailed prices and ages."""
    def __init__(self, x, rng):
        sample = x[np.sort(rng.choice(len(x), min(80000, len(x)), replace=False))]
        levels = np.linspace(.0, 1., 66)[1:-1]
        self.cuts = []
        self.category = {}
        for j, name in enumerate(NAMES):
            finite = sample[np.isfinite(sample[:, j]), j]
            cut = np.unique(np.quantile(finite, levels)) if len(finite) else np.array([])
            self.cuts.append(cut)
            if name in ("category", "location_id"):
                ids, counts = np.unique(finite, return_counts=True)
                self.category[j] = ids[np.argsort(-counts, kind="stable")[:10]]
        self.width = len(NAMES) + sum(map(len, self.category.values()))

    def transform(self, x):
        out = np.empty((len(x), self.width), dtype=np.uint8)
        next_extra = len(NAMES)
        for j, cut in enumerate(self.cuts):
            col = x[:, j]
            out[:, j] = np.where(np.isfinite(col), np.searchsorted(cut, col) + 1, 0)
            if j in self.category:
                categories = self.category[j]
                out[:, next_extra:next_extra + len(categories)] = col[:, None] == categories
                next_extra += len(categories)
        return out


class Prior:
    def fit(self, x, gains, sizes):
        u = prior_inputs(x)
        self.theta = cal_prior(u, gains, sizes, np.ones(len(x)))
        self.additive = AdditivePrior(NAMES)
        self.additive.fit(x, gains, sizes, u @ self.theta)
        return self

    def predict(self, x):
        return self.additive.predict(x, prior_inputs(x) @ self.theta)


def group_expectation(score, group_sizes, gains):
    starts = np.r_[0, group_sizes.cumsum()[:-1]]
    mass = np.add.reduceat(gains, starts)
    exp = np.exp(score - np.repeat(np.maximum.reduceat(score, starts), group_sizes))
    return np.repeat(mass / np.add.reduceat(exp, starts), group_sizes) * exp


def honest_leaf_ratios(tree, x_leaf, observed, expected):
    """Estimate corrections solely on the independent estimation queries."""
    slots = tree.apply(x_leaf, check_input=False)
    layout = tree.tree_
    total = np.bincount(slots, weights=observed, minlength=layout.node_count)
    exposure = np.bincount(slots, weights=expected, minlength=layout.node_count)
    parent = np.zeros(layout.node_count, dtype=np.int32)
    internal = np.flatnonzero(layout.children_left >= 0)
    for node in internal[::-1]:
        left, right = layout.children_left[node], layout.children_right[node]
        total[node] = total[left] + total[right]
        exposure[node] = exposure[left] + exposure[right]
        parent[left] = parent[right] = node
    # Ancestor fallback reduces average error for leaves with few estimated actions.
    # The root rate is one because the expected and observed masses agree per query.
    ratio = np.ones(layout.node_count)
    for node in range(1, layout.node_count):
        ratio[node] = (total[node] + PSEUDO_ACTIONS * ratio[parent[node]]) / (exposure[node] + PSEUDO_ACTIONS)
    return np.log(np.clip(ratio, .18, 5.5)).astype(np.float32)


def one_orientation(binned, group, gains, mass, partition, structure_id, leaf_id, rng):
    structure_groups = np.flatnonzero(partition == structure_id)
    leaf_rows = partition[group] == leaf_id
    x_leaf = np.array(binned[leaf_rows], dtype=np.float32, order="C")
    gains_leaf = gains[leaf_rows]
    mass_leaf = mass[leaf_rows]
    use_group = np.zeros(len(partition), dtype=bool)
    forest = []
    for _ in range(TREES):
        # Sampling whole query lists preserves within-list competition.
        use_group[:] = False
        sampled = rng.choice(structure_groups, int(.78 * len(structure_groups)), replace=False)
        use_group[sampled] = True
        rows = np.flatnonzero(use_group[group])
        exposure = np.maximum(mass[rows], 1e-8)
        tree = ExtraTreeRegressor(criterion="poisson", splitter="random", max_depth=9,
                                  max_features=14, min_samples_leaf=85,
                                  random_state=int(rng.integers(2**30)))
        tree.fit(binned[rows], gains[rows] / exposure, sample_weight=exposure)
        ratio = honest_leaf_ratios(tree, x_leaf, gains_leaf, mass_leaf)
        forest.append((tree, ratio))
    return forest


def run(stage):
    started = time.monotonic()
    rng = np.random.default_rng(SEED)
    root = ROOT / "fold2" if stage == "early" else ROOT
    days = array(root, "day_train")
    mask = days < 3 if stage == "valid" else np.ones(len(days), dtype=bool)
    fit = np.flatnonzero(mask)
    y = array(root, "y_train")[fit]
    actual_groups = array(root, "g_train")[fit]
    starts = group_starts(actual_groups)
    sizes = np.diff(np.r_[starts, len(fit)])
    pos = np.add.reduceat(y > 0, starts, dtype=np.int64)
    contact = np.add.reduceat(y == 3, starts, dtype=np.int64)
    active = (pos > 0) & (sizes > 1)
    retained = np.repeat(active, sizes)
    fit = fit[retained]
    y = y[retained]
    dcg = np.r_[0, (1 / np.log2(np.arange(2, 12))).cumsum()]
    ideal = dcg[np.minimum(pos[active], 10)] + 2 * dcg[np.minimum(contact[active], 10)]
    sizes = sizes[active]
    gain = y / np.repeat(ideal, sizes)
    group = np.repeat(np.arange(len(sizes)), sizes)
    x = features(Reader(root, "train"), fit)
    bins = Bins(x, rng)
    binned = bins.transform(x)
    partition = np.empty(len(sizes), dtype=np.int8)
    partition[rng.permutation(len(sizes))] = np.arange(len(sizes)) % 3
    models = []
    for prior_id in range(3):
        prior_rows = partition[group] == prior_id
        prior = Prior().fit(x[prior_rows], gain[prior_rows], sizes[partition == prior_id])
        mass = group_expectation(prior.predict(x), sizes, gain)
        other = [i for i in range(3) if i != prior_id]
        forest = []
        for structure_id, leaf_id in (other, other[::-1]):
            forest.extend(one_orientation(binned, group, gain, mass, partition, structure_id, leaf_id, rng))
        models.append((prior, forest))
        print(stage, "honest rotation", prior_id + 1, "seconds", round(time.monotonic() - started, 1), flush=True)
    del x, binned
    gc.collect()
    part = "valid" if stage == "valid" else "test"
    reader = Reader(root, part)
    n = int(array(root, "valid_mask").sum()) if stage == "valid" else len(array(root, "g_test"))
    prediction = np.empty(n, dtype=np.float32)
    for i in range(0, n, 85000):
        rows = np.arange(i, min(i + 85000, n))
        raw = features(reader, rows)
        dense = np.asarray(bins.transform(raw), dtype=np.float32, order="C")
        averaged = np.zeros(len(rows), dtype=np.float64)
        for prior, trees in models:
            adjustment = np.zeros(len(rows), dtype=np.float64)
            for tree, ratio in trees:
                adjustment += ratio[tree.apply(dense, check_input=False)]
            averaged += prior.predict(raw) + .90 * adjustment / len(trees)
        prediction[rows] = averaged / len(models)
    if not np.isfinite(prediction).all():
        raise ValueError("Forest emitted nonfinite scores")
    OUT.mkdir(exist_ok=True, parents=True)
    temp = OUT / f"pred_{stage}.partial.npy"
    np.save(temp, prediction)
    temp.replace(OUT / f"pred_{stage}.npy")
    print(stage, "rows", n, "trees", TREES * 6, "seconds", round(time.monotonic() - started, 1), flush=True)


def compare():
    day = array(ROOT, "day_train")
    rows = day == 3
    idx = day[day >= 3] == 3
    group = array(ROOT, "g_train")[rows]
    metric = PreparedNDCG(group, array(ROOT, "item_train")[rows], array(ROOT, "y_train")[rows])
    raw = np.load(OUT / "pred_valid.npy", mmap_mode="r")[idx]
    baseline = np.load(ROOT / "v3/final_valid.npy", mmap_mode="r")[idx]
    previous = metric.per_query(baseline)
    report = {"standalone": metric.mean(raw), "v3": float(np.nanmean(previous)), "checks": {}}
    for share in (.05, .10, .20):
        qscore = metric.per_query(blend_scores(group, baseline, raw, share))
        report["checks"][share] = {"ndcg": float(np.nanmean(qscore)), "delta": paired_delta(qscore, previous)}
    (OUT / "day3.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["valid", "early", "test", "compare"])
    stage = parser.parse_args().stage
    if stage == "compare":
        compare()
    else:
        run(stage)
