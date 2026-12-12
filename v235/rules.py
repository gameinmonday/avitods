"""Role-aware electronic model comparisons. Changes in V225 score units."""
from v235.peers import features, np

NAMES = ["local", "penalty", "merge", "agreed", "middle", "common", "merge_middle"]
LIMITED = {"middle", "common", "merge_middle"}


def shifts(b, a, rows):
    x = features(b, a, rows)
    # A conflict in the requested amount or model makes our price comparison unreliable.
    normal = (x.units > 0) & ~x.other_sku & ~x.different & ~x.award
    alternatives = x.by_sku
    up = normal & x.same_sku & alternatives.extra
    down = normal & (alternatives.under > 0)
    local = .10*up - .10*down
    penalty = -.10*(down & ~up)
    merged = local + .10*(x.award & x.same_sku)
    changes = {"local":local, "penalty":penalty, "merge":merged,
               "agreed":merged*x.same_sku, "middle":local,
               "common":penalty*(alternatives.under >= 2), "merge_middle":merged}
    result = {}
    for key, value in changes.items():
        delta = np.zeros(len(a))
        delta[x.ix] = value
        result[key] = delta
    return result


def apply(b, scores, delta):
    order = np.lexsort((b.d.item, -scores, b.d.group))
    rank = np.arange(len(order)) - np.repeat(b.starts,b.sizes)
    mask = (rank >= 3) & (rank < 10)
    take = order[mask]
    result = {}
    for key, d in delta.items():
        if key in LIMITED:
            z = scores[take] + d[take]
            move = take[np.lexsort((b.d.item[take], -z, b.d.group[take]))]
            # Use explicit ranks to avoid score ties. The outer positions stay unchanged.
            after = order.copy()
            after[mask] = move
            out = np.empty(len(order), dtype=float)
            out[after] = -rank
            result[key] = out
        else:
            result[key] = scores + d
    return result
