"""Public V235 offsets. Uses only raw CSV, the shared parsers and the current display."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
from v223.measures import ROOT, measure
from v235.parse import CATEGORIES, TYPES, parse


def raw(part, n):
    """Reconstruct display boundaries across compressed CSV chunks."""
    group = np.empty(n, dtype=np.int32)
    day = np.empty(n, dtype=np.int16)
    price = np.empty(n, dtype=np.float32)
    category = np.empty(n, dtype=np.int16)
    desc = np.zeros((n, 2), dtype=TYPES)
    stop, base, prev = 0, -1, ""
    cols = ["search_id", "price", "category", "day", "query", "title"]
    dtype = dict(search_id="str", price="float32", title="str", query="str")
    for frame in pd.read_csv(ROOT/f"data/{part}.csv.gz", usecols=cols, dtype=dtype,
                             keep_default_na=False, chunksize=50000):
        start, stop = stop, stop + len(frame)
        sl = slice(start, stop)
        ids = frame.search_id.to_numpy()
        new = np.r_[prev != ids[0], ids[1:] != ids[:-1]]
        group[sl] = base + np.cumsum(new, dtype=np.int32)
        prev, base = ids[-1], int(group[stop-1])
        day[sl] = frame.day
        price[sl] = frame.price
        category[sl] = frame.category
        for i, (q,t,c) in enumerate(zip(frame["query"], frame.title, frame.category), start):
            if c in CATEGORIES:
                desc[i,0] = parse(q,int(c))
                desc[i,1] = parse(t,int(c))
    assert stop == n
    measure.cache_clear()
    parse.cache_clear()
    return SimpleNamespace(rows=desc, price=price, group=group, category=category, day=day)


def prior_award(x):
    """V225 median test within the selected categories, before model matching."""
    q, t = x.rows.T
    ix = np.flatnonzero((x.price > 0) & (t["prior"] > 0))
    award = np.zeros(len(x.price), dtype=bool)
    edges = np.r_[0, 1 + np.flatnonzero(np.diff(x.group[ix])), len(ix)]
    for left,right in zip(edges, edges[1:]):
        if right-left < 3:
            continue
        take = ix[left:right]
        u = t["prior"][take].astype(float)
        if u.min() != u.max():
            p = x.price[take].astype(float)
            award[take] = (p <= np.median(p)) & (p < (.90*np.median(p/u))*u)
    return award & (q["known"] == 0)


def compare(x):
    """Independent exhaustive comparisons of like-for-like offers per display."""
    q,t = x.rows.T
    ix = np.flatnonzero((x.price > 0) & (t["sku"] > 0) & (t["gb"] > 0))
    high = np.zeros(len(t), dtype=bool)
    low = np.zeros(len(t), dtype=bool)
    edges = np.r_[0, 1+np.flatnonzero(np.diff(x.group[ix])), len(ix)]
    for left,right in zip(edges, edges[1:]):
        if right-left < 2:
            continue
        rows = ix[left:right]
        p, u = x.price[rows], t["gb"][rows]
        same = np.ones((len(rows), len(rows)), bool)
        for key in ["family","role","sku"]:
            vals = t[key][rows]
            same &= vals[:,None] == vals[None,:]
        low[rows] = (same & (u[:,None] == u) & (p[:,None] > p)).any(axis=1)
        high[rows] = (same.sum(axis=1) >= 3) & (
            same & (u[:,None] > u) & (p[:,None] <= p)).any(axis=1)
    return high, low


def offsets(x):
    q,t = x.rows.T
    prior = prior_award(x)
    high,low = compare(x)
    family = (t["family"] > 0) & (t["family"] == q["family"])
    asked = family & (t["sku"] > 0) & (t["sku"] == q["sku"])
    wrong = family & (q["sku"] > 0) & (q["sku"] != t["sku"])
    wrong |= ((t["role"] > 0) & (t["role"] == q["role"]) &
              (q["gb"] > 0) & (t["gb"] != q["gb"]))
    local = (.10*(high & asked)-.10*low)*(~prior & ~wrong)
    merge = local + .10*(prior & asked)
    return dict(local=local, penalty=-.10*(local < 0), merge=merge, agreed=merge*asked)


def test(b, a):
    """Four alternative additive float64 offsets in original test row order."""
    x = raw("test",len(a))
    starts = np.r_[0, 1+np.flatnonzero(np.diff(x.group))]
    np.testing.assert_array_equal(b.d.rows,np.arange(len(a)))
    np.testing.assert_array_equal(b.d.group,x.group)
    np.testing.assert_array_equal(starts,b.starts)
    np.testing.assert_array_equal(np.diff(np.r_[starts,len(a)]),b.sizes)
    np.testing.assert_array_equal(np.arange(len(a))-starts[x.group],b.d.item)
    np.testing.assert_array_equal(a[:,1],x.price)
    np.testing.assert_array_equal(a[:,3],x.category)
    return offsets(x)
