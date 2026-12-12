"""Small held-out-date guard for early comparisons, with explicit membership checks."""
from v138.cache import dataset
from v210.against import ANCHOR, PreparedNDCG
from v223.context import np, pd, OUT


def evaluate(b, s, m, variants):
    old = np.lexsort((b.d.item, -s, b.d.group))
    rank = np.arange(len(s)) - np.repeat(b.starts, b.sizes)
    keep = (rank < 10) & np.repeat(m.ideal > 0, b.sizes)
    first = np.r_[0, np.flatnonzero(np.diff(b.d.group[old[keep]])) + 1]
    d = m.discount[rank[keep]]
    norm = m.ideal[m.ideal > 0]

    def observe(indices):
        y = b.d.y[indices]
        return (np.add.reduceat(d * y, first) / norm,
                np.add.reduceat(3 * d * (y == 3), first) / norm,
                int(np.count_nonzero(y == 3)))

    base = old[keep]
    ref, contact, slots = observe(base)
    np.testing.assert_allclose(ref, m.per_query(s)[m.ideal > 0], rtol=0., atol=2.e-15)
    for name, shift in variants.items():
        assert shift.shape == s.shape and np.isfinite(shift).all()
        for policy, start in [("ten", 0), ("middle", 3), ("full", None)]:
            if start is None:
                new = np.lexsort((b.d.item, -(s+shift), b.d.group))[keep]
            else:
                new = base.copy()
                mask = rank[keep] >= start
                ix = base[mask]
                new[mask] = ix[np.lexsort((b.d.item[ix], -s[ix]-shift[ix], b.d.group[ix]))]
                assert np.array_equal(np.sort(new), np.sort(base))
                assert np.array_equal(b.d.group[new], b.d.group[base])
            v, c, n = observe(new)
            z = v - ref
            yield dict(day=int(b.d.name), model=name, policy=policy, n=len(ref),
                       moved=int(np.logical_or.reduceat(new != base, first).sum()),
                       slots=n-slots, gain=z.sum(), contact=(c-contact).sum(),
                       wins=int((z > 1e-14).sum()), losses=int((z < -1e-14).sum()))


def compare(factory, output):
    ref = pd.read_csv(ANCHOR / "per_query.csv.gz", float_precision="round_trip").set_index("query_index")
    records = []
    for day in (0, 1, 2):
        b, a, _ = dataset(day)
        assert b.d.name in ("0", "1", "2")
        scores = np.load(OUT / f"early_base{day}.npy")
        m = PreparedNDCG(b.d.group, b.d.item, b.d.y)
        ok = m.ideal > 0
        np.testing.assert_array_equal(m.per_query(scores)[ok], ref.loc[m.group_ids[ok], "joint"])
        records.extend(evaluate(b, scores, m, factory(b, a)))
        del b, a, m, scores
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / f"{output}_daily.csv", index=False)
    cols = ["model", "policy"]
    t = frame.drop(columns=["day"]).groupby(cols).sum()
    t["delta"] = t.gain / t.n
    t["contact_delta"] = t.contact / t.n
    v = t.join(frame.pivot(index=cols, columns="day", values="gain"))
    v.to_csv(OUT / f"{output}.csv")
    print(v[["moved", "wins", "losses", "slots", "delta", "contact_delta", 0, 1, 2]]
          .assign(delta=lambda x: x.delta * 1e6, contact_delta=lambda x: x.contact_delta * 1e6)
          .round(3).to_string())
