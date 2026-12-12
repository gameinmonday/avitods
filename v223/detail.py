"""Exploratory D0–2 decomposition of the low price and larger-unit signals."""
from unittest.mock import patch
from v194.common import analyze
from v223.context import rivals, GB, CHARGE, COUNT, MASS, VOLUME, np, read, OUT


def cached(b, a, z):
    assert b.d.name in ("0", "1", "2")
    return (np.load(OUT / f"early_base{b.d.name}.npy"),)


def split(r, b, a):
    p = a[:, 1].astype(float)
    rows = read(b)
    count, distinct, med, typical, rate, smaller, larger = rivals(b, p, rows)
    kind = rows["kind"][:, 1]
    units = rows["value"][:, 1].astype(float)
    bulk = np.isin(kind, [GB, CHARGE, COUNT, MASS, VOLUME])
    unspecified = rows["kind"][:, 0] == 0
    eligible = (count >= 3) & (distinct >= 2) & unspecified
    discount = eligible & (p <= med) & (p < .90 * rate * units)
    dominates = eligible & bulk & (smaller >= p)
    ratio = np.divide(p, rate * units, out=np.zeros_like(p), where=rate > 0)
    # Check context, alternative prices, and distribution of quantities.
    cells = {
        "all": eligible,
        "usual": units == typical,
        "below": units < typical,
        "above": units > typical,
        "large_group": count >= 10,
        "small_group": count < 10,
        "small_price": p <= med * .5,
        "ordinary_price": (p > med * .5) & (p <= med),
        "price_above": p > med,
        "low_rate": ratio < .9,
        "medium_rate": (ratio >= .9) & (ratio <= 1.1),
        "high_rate": ratio > 1.1,
        "memory": kind == GB,
        "memory_101": (kind == GB) & (a[:, 3] == 101),
        "memory_97": (kind == GB) & (a[:, 3] == 97),
        "memory_84": (kind == GB) & (a[:, 3] == 84),
        "memory_rest": (kind == GB) & ~np.isin(a[:, 3], [101, 97, 84]),
        "consumable": bulk & (kind != GB),
        "nonbulk": ~bulk,
        "undominated": larger > p,
        "also_dominated": larger <= p,
    }
    for key, sub in cells.items():
        for label, base in [("low", discount), ("better", dominates)]:
            if key == "nonbulk" and label == "better":
                continue
            if label == "low" and key in ("high_rate", "medium_rate", "low_rate", "price_above"):
                continue
            r.add(f"{label}_{key}", base & sub)
    for k, sel in [("smaller", smaller >= p), ("rate", (p <= med) & (ratio < .90))]:
        for cls, cond in [("bulk", bulk), ("memory", kind == GB)]:
            r.add(f"{k}_{cls}_explicit", sel & ~unspecified & (count >= 3) & (distinct > 1) & cond)
    wide = (count >= 3) & (distinct >= 2) & bulk & unspecified
    for term, cond in [("bulk", wide), ("affordable", wide & (p <= med)), ("more", dominates)]:
        r.bins(f"{term}_ratio", ratio, cond, [.4, .6, .8, 1., 1.2, 1.5])
    r.add("value_only", discount & ~dominates)
    r.add("pareto_only", dominates & ~discount)
    r.add("joint", discount & dominates)
    for label, sub in [("flat", distinct == 1), ("variable", distinct > 1)]:
        r.add(label + "_cheap", (count >= 3) & unspecified & bulk & sub & (p < med*.9))


if __name__ == "__main__":
    with patch("v194.common.current", side_effect=cached):
        analyze(OUT / "detail", split, 50)
