"""Counts of strictly smaller and like-for-like alternatives per display."""
from types import SimpleNamespace as NS
import pandas as pd
from v235.parse import (np, CATEGORIES, STORAGE, RAM, VRAM, BARE, EXTRA, FAULT, KIT, PAIR,
                       TEMPLATE, POSTFIX, PHONE_FAMILIES, CONSOLES, SYSTEMS, IPHONE,
                       TABLET, DRIVE, UNKNOWN)


def group_stats(query, price, qty, segment):
    use = (price > 0) & (qty > 0) & (segment > 0)
    ix = np.flatnonzero(use)
    table = pd.DataFrame(dict(query=query[ix], segment=segment[ix], price=price[ix],
                              qty=qty[ix], rate=price[ix]/qty[ix]))
    g = table.groupby(["query", "segment"], sort=False)
    def fill(vals, default=0.):
        x = np.full(len(price), default, dtype=float)
        x[ix] = vals
        return x
    typical = fill(g.qty.transform("median"))
    sticker = fill(g.price.transform("median"))
    rate = fill(g.rate.transform("median"))
    n = fill(g.price.transform("size"))
    unique = fill(g.qty.transform("nunique"))
    # Visit pairs in blocks of complete groups. For each alternative distinguish strict quantity
    # differences and price ties, including identical quotes at a common quantity.
    counts = np.zeros((len(price), 6), dtype=np.int32)
    if len(table):
        gid = g.ngroup().to_numpy()
        perm = np.argsort(gid, kind="stable")
        size = np.bincount(gid)
        first = size.cumsum() - size
        for start in range(0, len(size), 500):
            block = slice(start, start+500)
            count = size[block]
            ends = count.cumsum()
            rows = ix[perm[first[start]:first[start] + ends[-1]]]
            weight = np.repeat(count, count)
            left = np.repeat(rows, weight)
            right = rows[np.repeat(np.repeat(ends-count, count), weight) +
                         (np.arange(len(left)) - np.repeat(weight.cumsum()-weight, weight))]
            u, v = qty[left], qty[right]
            p, q = price[left], price[right]
            cuts = weight.cumsum()-weight
            for j, cond in enumerate([u > v, (u > v) & (p <= q), (u < v) & (p >= q),
                                      (u == v) & (p > q), (u == v) & (p < q), (u == v) & (p == q)]):
                counts[rows, j] = np.add.reduceat(cond, cuts, dtype=np.int32)
    less, win, lose, under, dearer, identical = counts.T
    valid = (n >= 3) & (unique >= 2)
    cheap = valid & (price <= sticker) & (price < .90 * rate * qty)
    return NS(n=n, unique=unique, valid=valid, typical=typical, sticker=sticker, cheap=cheap,
              rate=rate*qty, extra=valid & (win > 0), fewer=less, win=win, lose=lose,
              under=under, dearer=dearer, identical=identical)


def features(b, a, rows):
    ix = np.flatnonzero(np.isin(a[:,3], CATEGORIES))
    q, t = rows[ix].T
    query = b.d.group[ix]
    p = a[ix,1].astype(float)
    units = t["gb"].astype(float)
    role = t["role"]
    family = t["family"].astype(int)
    sku = t["sku"].astype(np.int64)
    old = group_stats(query, p, t["prior"].astype(float), np.ones(len(ix), int))
    by_role = group_stats(query, p, units, role)
    by_family = group_stats(query, p, units, np.where(family > 0, family*8+role, 0))
    by_sku = group_stats(query, p, units, np.where(sku > 0, (family*8+role)*1000000+sku, 0))
    award = old.cheap & (q["known"] == 0)
    extra = old.extra & ~award & (q["known"] == 0)
    same_family = (family > 0) & (family == q["family"])
    same_sku = (sku > 0) & same_family & (sku == q["sku"])
    other_sku = (sku > 0) & same_family & (q["sku"] > 0) & ~same_sku
    target = (q["gb"] > 0) & (units > 0) & (role == q["role"]) & (role > 0)
    same = target & (units == q["gb"])
    different = target & (units != q["gb"])
    return NS(ix=ix, p=p, q=q, t=t, units=units, role=role, family=family, sku=sku,
              old=old, by_role=by_role, by_family=by_family, by_sku=by_sku,
              award=award, extra=extra, same_family=same_family, same_sku=same_sku,
              other_sku=other_sku, target=target, same=same, different=different)


def sectors(x):
    return dict(phone=np.isin(x.family, PHONE_FAMILIES), console=np.isin(x.family, CONSOLES),
                gpu=x.role == VRAM, ram=x.role == RAM, drive=x.family == DRIVE,
                system=np.isin(x.family, SYSTEMS), tablet=x.family == TABLET)


def diagnostics(x):
    flags = x.t["flags"]
    h = x.old
    open_qty = x.q["gb"] == 0
    known = x.units > 0
    safe = known & ~x.other_sku & ~x.different
    advanced = safe & ~x.award
    same_ram = (x.q["ram"] > 0) & (x.q["ram"] == x.t["ram"])
    attrs = dict(
        stated=known, new_stated=known & (x.t["prior"] == 0), bare=(flags & BARE) != 0,
        paired=(flags & PAIR) != 0, kit=(flags & KIT) != 0, broken=(flags & FAULT) != 0,
        bundled=(flags & EXTRA) != 0, template=(flags & TEMPLATE) != 0,
        tail=(flags & POSTFIX) != 0, sku=x.same_sku, sku_conflict=x.other_sku,
        requested=x.same, mismatch=x.different, qty_agreement=same_ram & x.same,
        too_small=x.different & (x.units < x.q["gb"]),
        too_big=x.different & (x.units > x.q["gb"]),
        missing=~known & (x.q["gb"] > 0), no_query=known & open_qty,
        award=x.award, extra=x.extra, missed=safe & ~x.award & ~x.extra,
    )
    for k, s in sectors(x).items():
        attrs["award_"+k] = x.award & s
        attrs["extra_"+k] = x.extra & s
        attrs["known_"+k] = known & s
    for key, cond in dict(
        same_sku=x.same_sku, same_family=x.same_family, rest=~x.same_family,
        unsafe=~safe, no_request=open_qty,
        popular=h.n >= 10, thin=h.n < 10, wins=h.win >= 2, win_most=h.win*2 >= h.fewer,
        reliable=(h.lose == 0), conflict=h.lose >= 1, equal=h.identical >= 2,
        low_rate=x.p < h.rate*.9, high_rate=x.p > h.rate*1.1,
        cheaper=x.p <= h.sticker, dearer=x.p > h.sticker,
        large=x.t["prior"] > h.typical, small=x.t["prior"] <= h.typical,
        confirms=x.by_family.extra, no_competitor=~x.by_family.extra,
        lower_exists=h.under > 0, lowest=(h.under == 0) & (h.dearer > 0),
    ).items():
        attrs["extra_"+key] = x.extra & cond
        attrs["award_"+key] = x.award & cond
    for group, z in [("role",x.by_role), ("family",x.by_family), ("sku",x.by_sku)]:
        best = (z.under == 0) & (z.dearer > 0)
        for label, cond in dict(
            cheap=z.cheap, bonus=z.extra, stronger=z.extra & (z.win >= 2),
            best=z.extra & (z.lose == 0) & (z.win*2 >= z.fewer),
            typical=z.extra & (x.units >= z.typical),
            affordable=z.extra & (x.p <= z.sticker), costly=z.extra & (x.p > z.sticker),
            protected=z.extra & (z.lose == 0), ambiguous=z.extra & (z.lose >= 1),
            matched=z.extra & x.same_sku, no_sku=z.extra & ~x.same_sku,
            unit_rate=z.extra & (x.p < .90*z.rate),
            undercut=best, alternatives=z.under > 0, identical=z.identical >= 2,
            equalized=best & z.extra, disadvantaged=z.lose >= 2,
        ).items():
            attrs[group+"_"+label] = advanced & cond
    return attrs


def checks():
    rng = np.random.default_rng(42)
    n = 2500
    g = np.repeat(np.arange(n), rng.integers(1, 25, size=n))
    p = rng.integers(0, 10, size=len(g))
    u = rng.integers(0, 6, size=len(g))
    label = rng.integers(0, 3, size=len(g))
    z = group_stats(g, p, u, label)
    for i in np.flatnonzero(z.n > 0)[::13]:
        match = (g == g[i]) & (label == label[i]) & (p > 0) & (u > 0)
        assert z.n[i] == match.sum()
        assert z.unique[i] == len(set(u[match]))
        assert z.win[i] == np.count_nonzero(match & (p >= p[i]) & (u < u[i]))
        assert z.lose[i] == np.count_nonzero(match & (p <= p[i]) & (u > u[i]))
        assert z.under[i] == np.count_nonzero(match & (p < p[i]) & (u == u[i]))
        assert z.identical[i] == np.count_nonzero(match & (p == p[i]) & (u == u[i]))
        assert abs(z.rate[i] - np.median(p[match]/u[match]) * u[i]) < 1e-14


if __name__ == "__main__":
    checks()
