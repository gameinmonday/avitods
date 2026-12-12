"""Alternative price-per-unit offsets, evaluated on D0–2 before any late validation."""
from v223.context import rivals, GB, CHARGE, COUNT, MASS, VOLUME, SPACED, CAPITAL, np, read


def adjustments(b, prices, rows):
    count, distinct, med, typical, rate, smaller, _ = rivals(b, prices, rows)
    group = rows["kind"][:, 1]
    units = rows["value"][:, 1].astype(float)
    eligible = (count >= 3) & (distinct >= 2) & (rows["kind"][:, 0] == 0)
    bulk = np.isin(group, [GB, CHARGE, COUNT, MASS, VOLUME])
    low = eligible & (prices <= med)
    discount = low & (prices < .90 * rate * units)
    costly = low & (prices > 1.10 * rate * units)
    dominates = eligible & bulk & (smaller >= prices)
    style = (group == GB) & ((rows["flags"][:, 1] & (SPACED | CAPITAL)) == (SPACED | CAPITAL))
    return dict(
        sticker=.15 * low,
        value=.15 * discount,
        bulk=.15 * (discount & bulk),
        pareto=.15 * dominates,
        both=.10 * discount + .10 * dominates,
        two_sides=.15 * discount - .10 * (costly & bulk),
        letter=.10 * style,
    )


def factory(b, a):
    return adjustments(b, a[:, 1].astype(float), read(b))


if __name__ == "__main__":
    from v223.early_ndcg import compare
    compare(factory, "selection")
