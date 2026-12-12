"""Early-only refinement motivated by cheap storage in D0–2."""
from v223.context import rivals, GB, CHARGE, COUNT, MASS, VOLUME, np, read


def adjustments(b, prices, rows):
    count, distinct, med, _, rate, smaller, _ = rivals(b, prices, rows)
    group = rows["kind"][:, 1]
    units = rows["value"][:, 1].astype(float)
    eligible = (count >= 3) & (distinct >= 2) & (rows["kind"][:, 0] == 0)
    bulk = np.isin(group, [GB, CHARGE, COUNT, MASS, VOLUME])
    discount = eligible & (prices <= med) & (prices < .90 * rate * units)
    storage = discount & (group == GB)
    dominates = eligible & bulk & (smaller >= prices)
    return dict(
        memory=.15 * storage,
        strong=.30 * storage,
        intersection=.20 * (discount & dominates),
        union=.15 * (storage | dominates),
        stacked=.15 * storage + .10 * dominates,
        pair=.30 * dominates,
        large=.15 * (discount & (count >= 10)),
    )


def factory(b, a):
    return adjustments(b, a[:, 1].astype(float), read(b))


if __name__ == "__main__":
    from v223.early_ndcg import compare
    compare(factory, "refine")
