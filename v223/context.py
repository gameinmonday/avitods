"""Price and value relative to competing amounts in the same display."""
from v223.measures import (OUT, GB, CHARGE, POWER, COUNT, VOLUME, MASS, AREA, INCH,
                           LENGTH, DISPLAY, SPACED, CYRILLIC, CAPITAL, DECIMAL, END,
                           MULTIPLE, np, pd)


def read(b):
    with np.load(OUT / f"day{b.d.name}.npz") as f:
        rows = f["parts"]
    assert rows.shape == (len(b.d.group), 2)
    return rows


def rivals(b, prices, rows):
    """Minimum prices of larger quantities and maximum prices of smaller quantities."""
    kind = rows["kind"][:, 1]
    units = rows["value"][:, 1].astype(float)
    one = (rows["flags"][:, 1] & MULTIPLE) == 0
    use = (kind > 0) & one & (prices > 0) & (units > 0)
    ix = np.flatnonzero(use)
    table = pd.DataFrame(dict(g=b.d.group[ix], kind=kind[ix], p=prices[ix], qty=units[ix],
                              per=prices[ix] / units[ix]))
    group = table.groupby(["g", "kind"], sort=False)
    def fill(vals, default=0.):
        x = np.full(len(prices), default, dtype=float)
        x[ix] = vals
        return x
    # Values at the median include the candidate. Strict inequalities reject flat groups.
    count = fill(group.p.transform("size"))
    unique = fill(group.qty.transform("nunique"))
    med = fill(group.p.transform("median"))
    typical = fill(group.qty.transform("median"))
    per = fill(group.per.transform("median"))
    # Min and max attached to a whole quantity level, before scanning neighbouring levels.
    lo = table.groupby(["g", "kind", "qty"], sort=True).p.agg(["min", "max"]).reset_index()
    ids = ["g", "kind"]
    lo["less"] = lo.groupby(ids, sort=False)["max"].cummax()
    lo["more"] = lo.iloc[::-1].groupby(ids, sort=False)["min"].cummin()
    lo["less"] = lo.groupby(ids, sort=False).less.shift(1, fill_value=0.)
    lo["more"] = lo.groupby(ids, sort=False).more.shift(-1, fill_value=np.inf)
    rivals = table.merge(lo[["g", "kind", "qty", "less", "more"]], how="left", sort=False,
                         validate="m:1")
    return count, unique, med, typical, per, fill(rivals.less), fill(rivals.more, np.inf)


def observations(b, prices, rows):
    qk, tk = rows["kind"].T
    qv, tv = rows["value"].astype(float).T
    qf, tf = rows["flags"].T
    def total(x):
        return np.repeat(np.add.reduceat(x, b.starts, dtype=np.int64), b.sizes)
    covered = tk > 0
    den = np.repeat(b.sizes, b.sizes)
    common = total(covered) / den
    one = (tf & MULTIPLE) == 0
    known = (qk == tk) & covered & one & ((qf & MULTIPLE) == 0)
    exact = known & np.isclose(qv, tv, rtol=.001)
    high = known & ~exact & (tv > qv)
    low = known & ~exact & (tv < qv)
    choices = total(exact) > 0
    capacity = (tk == GB)
    more_is_better = np.isin(tk, (GB, MASS, VOLUME, COUNT, CHARGE))
    other = np.isin(tk, (LENGTH, AREA, INCH, POWER, DISPLAY))
    unspecified = qk == 0
    count, distinct, med, typical, rate, smaller, larger = rivals(b, prices, rows)
    peers = (count >= 3) & (distinct >= 2) & unspecified
    bulk = peers & more_is_better
    big = peers & (tv > typical)
    small = peers & (tv < typical)
    price_high = prices > med
    dear = prices > 1.10 * rate * tv
    cheap = prices < .90 * rate * tv
    s = {
        "explicit": covered,
        "single": covered & one,
        "multiple": covered & ~one,
        "omitted_25": ~covered & (common >= .25),
        "omitted_50": ~covered & (common >= .50),
        "stated_rare": covered & (common <= .15),
        "stated_common": covered & (common >= .50),
        "identical": exact,
        "requested_larger": low,
        "requested_smaller": high,
        "conflict": (low | high),
        "conflict_with_choice": (low | high) & choices,
        "unstated_when_requested": (qk > 0) & ~covered & choices,
        "favourable_rate_expensive": peers & price_high & cheap,
        "poor_rate_cheap": peers & ~price_high & dear,
        "poor_rate_expensive": peers & price_high & dear,
        "favourable_rate_cheap": peers & ~price_high & cheap,
        "more_expensive": big & price_high,
        "more_affordable": big & ~price_high,
        "less_expensive": small & price_high,
        "less_affordable": small & ~price_high,
        "big": big,
        "small": small,
        "dominated": peers & (larger <= prices),
        "dominates": peers & (smaller >= prices),
        "typical_dear": peers & (tv == typical) & dear,
        "typical_cheap": peers & (tv == typical) & cheap,
        "quoted_vs_total": peers & ((cheap & price_high) | (dear & ~price_high)),
    }
    for key in ["favourable_rate_expensive", "poor_rate_cheap", "more_expensive",
                "more_affordable", "less_expensive", "less_affordable", "big",
                "small", "dominated", "dominates", "typical_dear", "typical_cheap"]:
        s["bulk_" + key] = bulk & s[key]
    for key, cond in [("memory", capacity), ("other", other),
                      ("consumable", more_is_better & ~capacity), ("all", covered)]:
        for label, style in [
            ("packed", (tf & SPACED) == 0),
            ("spaced", (tf & SPACED) > 0),
            ("cyrillic", (tf & CYRILLIC) > 0),
            ("capital", (tf & CAPITAL) > 0),
            ("tail", (tf & END) > 0),
            ("decimal", (tf & DECIMAL) > 0),
            ("uniform_case", ((tf & CAPITAL) > 0) & ((tf & SPACED) > 0)),
        ]:
            s[key + "_" + label] = cond & style
    return s
