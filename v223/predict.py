"""Recompute both V223 offsets from raw CSV. No results, training cache or labels needed."""
from types import SimpleNamespace
import numpy as np
import pandas as pd

from v223.measures import ROOT, GB, CHARGE, MASS, VOLUME, COUNT, MULTIPLE, measure

BULK = (GB, CHARGE, MASS, VOLUME, COUNT)


def raw(part, n, on_queries=None):
    """Retain numeric columns only. Reconstruct group boundaries across CSV chunks."""
    group = np.empty(n, dtype=np.int32)
    day = np.empty(n, dtype=np.int16)
    price = np.empty(n, dtype=np.float32)
    category = np.empty(n, dtype=np.int16)
    stated = np.empty(n, dtype=bool)
    topic = np.empty(n, dtype=np.uint8)
    amount = np.empty(n, dtype=np.float32)
    flag = np.empty(n, dtype=np.uint8)
    cols = ["search_id", "day", "price", "category", "query", "title"]
    types = dict(search_id="str", price="float32", title="str", query="str")
    previous, base, start = "", -1, 0
    for frame in pd.read_csv(ROOT / f"data/{part}.csv.gz", usecols=cols, dtype=types,
                             keep_default_na=False, chunksize=50000):
        end = start + len(frame)
        sl = slice(start, end)
        ids = frame.search_id.to_numpy()
        new = np.r_[ids[0] != previous, ids[1:] != ids[:-1]]
        group[sl] = base + np.cumsum(new, dtype=np.int32)
        if on_queries is not None:
            on_queries(group[sl][new], frame["query"].to_numpy()[new])
        previous, base = ids[-1], int(group[end-1])
        price[sl] = frame.price
        category[sl] = frame.category
        day[sl] = frame.day
        for i, (q, title, cat) in enumerate(zip(frame["query"], frame.title, frame.category), start):
            stated[i] = bool(measure(q, int(cat))[0])
            topic[i], amount[i], flag[i] = measure(title, int(cat))
        start = end
    measure.cache_clear()
    assert start == n
    return SimpleNamespace(group=group, day=day, price=price, category=category, stated=stated,
                           topic=topic, amount=amount, flag=flag)


def direct(x):
    """Per-slate exhaustive comparisons, independent of the grouped price scans."""
    eligible = (x.price > 0) & (x.amount > 0) & ((x.flag & MULTIPLE) == 0) & np.isin(x.topic, BULK)
    ix = np.flatnonzero(eligible)
    cheap = np.zeros(len(x.group), dtype=bool)
    better = np.zeros_like(cheap)
    if len(ix):
        edges = np.r_[0, 1 + np.flatnonzero(np.diff(x.group[ix])), len(ix)]
        for lo, hi in zip(edges, edges[1:]):
            if hi-lo < 3:
                continue
            block = ix[lo:hi]
            kinds = x.topic[block]
            for k in np.unique(kinds):
                rows = block[kinds == k]
                if len(rows) < 3:
                    continue
                q = x.amount[rows].astype(np.float64)
                if q.min() == q.max():
                    continue
                p = x.price[rows].astype(np.float64)
                if k == GB:
                    cheap[rows] = (p <= np.median(p)) & (p < (.90 * np.median(p/q)) * q)
                better[rows] = np.any((q[:, None] > q[None, :]) &
                                      (p[:, None] <= p[None, :]), axis=1)
    return cheap & ~x.stated, better & ~x.stated


def check_order(b, a, x):
    n = len(a)
    np.testing.assert_array_equal(b.d.rows, np.arange(n))
    np.testing.assert_array_equal(x.group, b.d.group)
    starts = np.r_[0, 1+np.flatnonzero(np.diff(x.group))]
    np.testing.assert_array_equal(starts, b.starts)
    np.testing.assert_array_equal(np.diff(np.r_[starts, n]), b.sizes)
    np.testing.assert_array_equal(np.arange(n)-starts[x.group], b.d.item)
    np.testing.assert_array_equal(x.price, a[:, 1])
    np.testing.assert_array_equal(x.category, a[:, 3])


def offsets(x):
    memory, pareto = direct(x)
    return {"memory": .15 * memory, "union": .15 * (memory | pareto)}


def test(b, a):
    """Return two alternative float64 additions, in the original order of test rows."""
    x = raw("test", len(a))
    check_order(b, a, x)
    return offsets(x)
