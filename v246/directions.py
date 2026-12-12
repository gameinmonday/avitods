"""The first candidate is the upper boundary of a closely spaced pCTR group."""
import numpy as np


def terms(b, a, graph):
    margin = graph['gap_above']
    minority = graph['minor_side']
    low = graph['low_minority']
    measured = a[:, 0] > 0
    return dict(front=.10*margin, minority=.20*minority*measured, low=.35*low*measured,
                both=.10*margin + .20*minority*measured)


def order(b, s, adjustments):
    rank = np.arange(len(s)) - np.repeat(b.starts, b.sizes)
    old = np.lexsort((b.d.item, -s, b.d.group))
    result = {}
    for key, (d, first, last) in adjustments.items():
        subset = (rank >= first-1) & (rank < last)
        take = old[subset]
        perm = old.copy()
        local = np.lexsort((b.d.item[take], -(s[take]+d[take]), b.d.group[take]))
        perm[subset] = take[local]
        val = np.empty_like(s)
        val[perm] = -rank
        result[key] = val
    return result
