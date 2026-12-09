"""Contest NDCG and within-query blending. Run this file to check the metric."""

import math

import numpy as np


def group_starts(group):
    """Row offsets for a nonempty array whose rows are contiguous by query."""
    group = np.asarray(group)
    if group.ndim != 1 or group.size == 0:
        raise ValueError("group must be a nonempty vector")
    return np.r_[0, np.flatnonzero(group[:-1] != group[1:]) + 1]


def _finite_scores(scores, n):
    scores = np.asarray(scores)
    if scores.shape != (n,) or not np.isfinite(scores).all():
        raise ValueError("scores must give one finite value for every row")
    if scores.dtype.kind != "f":
        scores = scores.astype(np.float64)
    return scores


class PreparedNDCG:
    """Precompute tie order and IDCG. Supply raw string item IDs or their lexical ranks."""

    def __init__(self, group, item, y):
        group = np.asarray(group)
        item = np.asarray(item)
        self.y = np.asarray(y)
        self.starts = group_starts(group)
        if item.shape != group.shape or self.y.shape != group.shape:
            raise ValueError("group, item, and y must be equally sized vectors")
        if not np.isin(self.y, [0, 1, 3]).all():
            raise ValueError("contest labels must be 0, 1, or 3")
        self.group_ids = group[self.starts]
        if np.unique(self.group_ids).size != self.group_ids.size:
            raise ValueError("all rows from each query must be contiguous")
        self.sizes = np.diff(np.r_[self.starts, group.size])
        self.discount = 1.0 / np.log2(np.arange(2, 12))
        discounts_up_to = np.r_[0.0, self.discount.cumsum()]
        contacts = np.add.reduceat(self.y == 3, self.starts, dtype=np.int64)
        positive = np.add.reduceat(self.y > 0, self.starts, dtype=np.int64)
        self.ideal = (2 * discounts_up_to[np.minimum(contacts, 10)]
                      + discounts_up_to[np.minimum(positive, 10)])

        # Equal-length queries form dense arrays. Sorting each row separately
        # keeps repeated model comparisons cheap and avoids padding long queries.
        self._blocks = []
        order_by_length = np.argsort(self.sizes, kind="stable")
        boundaries = group_starts(self.sizes[order_by_length])[1:]
        index_dtype = np.int32 if group.size < 2**31 else np.int64
        for queries in np.split(order_by_length, boundaries):
            length = int(self.sizes[queries[0]])
            batch_size = max(1, 500_000 // length)
            offsets = np.arange(length, dtype=index_dtype)
            for start in range(0, queries.size, batch_size):
                batch = queries[start:start + batch_size]
                rows = self.starts[batch].astype(index_dtype)[:, None] + offsets
                tie_order = np.argsort(item[rows], axis=1, kind="stable")
                rows = np.take_along_axis(rows, tie_order, axis=1)
                self._blocks.append((batch, rows))

    def per_query(self, scores):
        """One score per query in input order. Zero-IDCG queries receive NaN."""
        scores = _finite_scores(scores, self.y.size)
        values = np.full(self.starts.size, np.nan)
        for queries, rows in self._blocks:
            ranking = np.argsort(-scores[rows], axis=1, kind="stable")[:, :10]
            ranked_rows = np.take_along_axis(rows, ranking, axis=1)
            dcg = np.einsum("ij,j->i", self.y[ranked_rows], self.discount[:ranking.shape[1]])
            ideal = self.ideal[queries]
            values[queries] = np.divide(dcg, ideal, out=np.full(ideal.shape, np.nan),
                                        where=ideal > 0)
        return values

    def mean(self, scores):
        values = self.per_query(scores)
        return float(np.mean(values[self.ideal > 0])) if np.any(self.ideal > 0) else math.nan


def ndcg_at_10(group, item, y, scores):
    return PreparedNDCG(group, item, y).mean(scores)


def standardize_by_query(group, scores):
    """Zero-mean, unit-variance scores within each query. Constant queries get zero."""
    starts = group_starts(group)
    scores = _finite_scores(scores, len(group)).astype(np.float64, copy=False)
    sizes = np.diff(np.r_[starts, scores.size])
    # Subtract a query reference first so the constant case is exactly zero.
    centered = scores - np.repeat(scores[starts], sizes)
    means = np.add.reduceat(centered, starts) / sizes
    centered -= np.repeat(means, sizes)
    scales = np.sqrt(np.add.reduceat(centered ** 2, starts) / sizes)
    return centered / np.repeat(np.where(scales > 0, scales, 1), sizes)


def blend_scores(group, boost, neural, neural_weight):
    """Blend separately standardized scores. Endpoints return the original scores."""
    if not 0 <= neural_weight <= 1:
        raise ValueError("neural_weight must lie between 0 and 1")
    if neural_weight == 0:
        return _finite_scores(boost, len(group))
    if neural_weight == 1:
        return _finite_scores(neural, len(group))
    return ((1 - neural_weight) * standardize_by_query(group, boost)
            + neural_weight * standardize_by_query(group, neural))


def paired_delta(candidate, reference):
    """Mean paired NDCG difference and approximate 95% normal CI across queries."""
    delta = np.asarray(candidate, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    delta = delta[np.isfinite(delta)]
    n = delta.size
    mean = float(delta.mean()) if n else math.nan
    radius = 1.96 * float(delta.std(ddof=1)) / math.sqrt(n) if n > 1 else math.nan
    return {"n": int(n), "mean": mean, "ci95": [mean - radius, mean + radius]}


def compare(group, item, y, boost, neural, selection_query_mask,
            weights=(0.0, 0.25, 0.5, 0.75, 1.0)):
    """Select neural weight on specified queries, then report on their held-out complement.

    The mask has one boolean per contiguous query, including zero-IDCG queries.
    A temporal mask is appropriate for future-day test data. Both portions must
    contain at least one query with an action. Deltas use paired query scores.
    """
    metric = PreparedNDCG(group, item, y)
    select = np.asarray(selection_query_mask)
    if select.dtype != np.bool_ or select.shape != metric.ideal.shape:
        raise ValueError("expected one selection boolean per query")
    test = ~select & (metric.ideal > 0)
    select = select & (metric.ideal > 0)
    if not select.any() or not test.any():
        raise ValueError("selection and holdout must each include eligible queries")
    b = standardize_by_query(group, boost)
    n = standardize_by_query(group, neural)
    candidates = sorted(set(float(w) for w in weights))
    if not candidates or not all(0 <= w <= 1 for w in candidates):
        raise ValueError("provide neural weights in [0, 1]")
    baseline = metric.per_query(boost)
    neural_only = metric.per_query(neural)
    results = {}
    best = None
    for w in candidates:
        if w == 0:
            values = baseline
        elif w == 1:
            values = neural_only
        else:
            values = metric.per_query((1 - w) * b + w * n)
        results[w] = float(values[select].mean())
        if best is None or results[w] > results[best]:
            best, chosen = w, values
    return {"neural_weight": best, "selection": results, "n_select": int(select.sum()),
            "n_holdout": int(test.sum()), "holdout_boost": float(baseline[test].mean()),
            "holdout_neural": float(neural_only[test].mean()),
            "holdout_chosen": float(chosen[test].mean()),
            "chosen_minus_boost": paired_delta(chosen[test], baseline[test]),
            "chosen_minus_neural": paired_delta(chosen[test], neural_only[test]),
            "neural_minus_boost": paired_delta(neural_only[test], baseline[test])}


def _self_check():
    rng = np.random.default_rng(42)
    sizes = np.array([3, 1, 12, 16, 3, 1, 10, 12, 301])
    group = np.repeat(np.arange(len(sizes)) * 3, sizes)
    y = rng.choice([0, 1, 3], group.size)
    y[group == 0] = 0
    item = np.array([f"item_{i}" for i in rng.permutation(group.size)])
    scores = rng.integers(0, 4, group.size).astype(np.float32)
    reference = []
    for query in np.unique(group):
        idx = np.where(group == query)[0]
        ranked = sorted(idx, key=lambda i: (-float(scores[i]), item[i]))[:10]
        dcg = sum(y[i] / math.log2(j + 2) for j, i in enumerate(ranked))
        ideal = sum(label / math.log2(j + 2)
                    for j, label in enumerate(sorted(y[idx], reverse=True)[:10]))
        reference.append(dcg / ideal if ideal else math.nan)
    lexical = np.unique(item, return_inverse=True)[1]
    metric = PreparedNDCG(group, lexical, y)
    np.testing.assert_allclose(metric.per_query(scores), reference, equal_nan=True)
    np.testing.assert_allclose(ndcg_at_10(group, item, y, scores), np.nanmean(reference))
    np.testing.assert_allclose(standardize_by_query(group, np.ones_like(scores)), 0)
    report = compare(group, lexical, y, scores, scores, metric.group_ids % 2 == 0)
    np.testing.assert_allclose(report["chosen_minus_boost"]["mean"], 0)
    perfect = metric.per_query(y)
    np.testing.assert_allclose(perfect[np.isfinite(perfect)], 1)
    assert np.isnan(ndcg_at_10([0], ["a"], [0], [1]))


if __name__ == "__main__":
    _self_check()
    print("NDCG, tie handling, and blend checks passed.")
