"""Reproduce the old union experiments and trace the same D4 slates through the gap.
Only aggregate cuts and counts are written. No V235/V236 candidate enters this audit.
"""
from pathlib import Path
from v233.base import ROOT, np, pd, dataset, read, PreparedNDCG, ci, original, digest, write, rerank
from v223.context import read as quantities
from v223.rule import effects
from v223.measures import GB, MASS, VOLUME, CHARGE, COUNT
from v178.edge import edge, heads

OUT = ROOT / "results_v234"
SOURCES = {"memory": "225/stack", "union": "225/stack", "edge": "228/rescue",
           "inside": "228/rescue"}
UNITS = {GB: "memory", MASS: "mass", VOLUME: "volume", COUNT: "count", CHARGE: "charge"}
WEIGHTS = 1. / np.log2(2. + np.arange(10))
SLOPE = WEIGHTS - np.r_[WEIGHTS[1:], 0.]


def load_scores(b, a, key):
    """The V223 extra bonus is disjoint from the V225 bonus and the same for any anchor."""
    ref = read(key)
    parts = effects(b, a)
    extra = parts["union"] - parts["memory"]
    assert np.isin(extra, [0., .15]).all()
    full = ref + extra
    if key == "gap":
        p = Path("/tmp/gap98")
        np.testing.assert_array_equal(b.d.rows, np.load(p/"provenance/test_rows.npy"))
        prob = np.stack([np.load(p/f"gap_networks/{i}.npy") for i in [20262, 67031, 67049]])
    else:
        prob = heads(b)
    guarded = edge(b, a, ref, full, prob)["veto"]
    scores = dict(memory=ref, union=full, edge=guarded, inside=rerank(b, ref, full-ref))
    return scores, extra


def verify(m, ok, key, name, scores):
    src = ROOT / f"results_v{SOURCES[name]}"
    actual = m.per_query(scores)[ok]
    if key == "gap":
        ref = pd.read_csv(src / "gap.csv", float_precision="round_trip").set_index("model")
        assert abs(actual.mean() - ref.at[name, "ndcg"]) < 1.e-14
    else:
        ref = pd.read_csv(src / "per_query.csv.gz", float_precision="round_trip").set_index("query_index")
        np.testing.assert_array_equal(actual, ref.loc[m.group_ids[ok], name])
    return actual


def ranks(b, scores):
    indices = np.lexsort((b.d.item, -scores, b.d.group))
    rank = np.empty(len(scores), dtype=np.int32)
    rank[indices] = np.arange(len(scores)) - np.repeat(b.starts, b.sizes)
    return rank


def trace_day(key, meta):
    b, a, _ = dataset(4 if key == "gap" else int(key))
    scores, extra = load_scores(b, a, key)
    rows = quantities(b)
    unit = rows["kind"][:, 1]
    assert np.isin(unit[extra > 0], list(UNITS)).all()
    m = PreparedNDCG(b.d.group, b.d.item, b.d.y)
    ok = m.ideal > 0
    qid = m.group_ids[ok]
    info = meta.loc[qid]
    all_ix = np.repeat(np.cumsum(ok)-1, b.sizes)
    valid = np.repeat(ok, b.sizes)
    ref = verify(m, ok, key, "memory", scores.pop("memory"))
    old = ranks(b, read(key))
    events, queries = [], []
    for model, score in scores.items():
        val = verify(m, ok, key, model, score)
        new = ranks(b, score)
        moves = np.flatnonzero(valid & (old != new) & (np.minimum(old, new) < 10))
        transferred = np.zeros(len(qid))
        for cut in range(1, 11):
            idx = moves[(old[moves] < cut) != (new[moves] < cut)]
            entering = new[idx] < cut
            # Every new prefix member was given the supplemental .15. Every departing one was not.
            np.testing.assert_array_equal(extra[idx] > 0, entering)
            g = all_ix[idx]
            np.testing.assert_array_equal(np.bincount(g[entering], minlength=len(qid)),
                                          np.bincount(g[~entering], minlength=len(qid)))
            local = np.zeros(len(qid), np.uint32)
            np.bitwise_or.at(local, g[entering], (1 << unit[idx[entering]].astype(np.uint32)))
            names = pd.Series(local[g]).map({1 << k: v for k, v in UNITS.items()}).fillna("mixed")
            y = b.d.y[idx]
            weight = np.where(entering, 1., -1.) * SLOPE[cut-1] / m.ideal[ok][g]
            gain = y * weight
            transferred += np.bincount(g, weights=gain, minlength=len(qid))
            events.append(pd.DataFrame(dict(period=key, model=model, cut=cut, unit=names,
                q=qid[g], row=b.d.rows[idx], entering=entering, gain=gain, contact=gain*(y == 3),
                opens=np.where(entering, 1, -1)*(y == 1), calls=np.where(entering, 1, -1)*(y == 3))))
        np.testing.assert_allclose(transferred, val-ref, atol=1e-15, rtol=0.)
        queries.append(pd.DataFrame(dict(period=key, model=model, q=qid,
            delta=val-ref, v225=ref, value=val, component=info.component.to_numpy(),
            w=info.pooled_odds.clip(.2, 5.).to_numpy())))
    print("verified", key, len(ref), flush=True)
    return pd.concat(events, ignore_index=True), pd.concat(queries, ignore_index=True)


def aggregate(ev, qu):
    summary, parts, units = [], [], []
    for tag, days in [(str(i), [str(i)]) for i in range(5)] + [
        ("early", ["0","1","2"]), ("late", ["3","4"]), ("all", list("01234")), ("gap", ["gap"])]:
        for model in ["union", "edge", "inside"]:
            q = qu[qu.period.isin(days) & (qu.model == model)]
            e = ev[ev.period.isin(days) & (ev.model == model)]
            n = len(q)
            d = q.delta.to_numpy()
            c = ci(d, np.ones(n), pd.MultiIndex.from_frame(q[["period", "component"]]))
            def stats(z):
                return dict(touched=int(z.q.nunique()), crossings=int(z.entering.sum()),
                            gain=z.gain.sum()/n, opens=int(z.opens.sum()), contacts=int(z.calls.sum()),
                            contact_gain=z.contact.sum()/n)
            rows = {k: stats(f) for k, f in e.groupby("cut")}
            for k, terms in rows.items():
                parts.append(dict(period=tag, model=model, cut=k, n=n, **terms))
            assert abs(sum(v["gain"] for v in rows.values()) - d.mean()) < 2e-15
            if model == "inside":
                assert 10 not in rows
            for label, h in e.groupby("unit"):
                # Slots are counted only at cutoff 10, not summed across different cutoffs.
                f = h[h.cut == 10]
                units.append(dict(period=tag, model=model, unit=label, n=n, touched=h.q.nunique(),
                    gain=h.gain.sum()/n, first=h[h.cut == 1].gain.sum()/n, edge=f.gain.sum()/n,
                    middle=h[h.cut.between(2, 9)].gain.sum()/n, contact=h.contact.sum()/n,
                    open_slots=f.opens.sum(), contact_slots=f.calls.sum()))
            z = np.sort(d)
            summary.append(dict(period=tag, model=model, n=n, v225=q.v225.mean(), score=q.value.mean(),
                delta=d.mean(), weighted=np.average(d, weights=q.w), low95=c["ci95"][0], high95=c["ci95"][1],
                first=e[e.cut == 1].gain.sum()/n, middle=e[e.cut.between(2, 9)].gain.sum()/n,
                edge=e[e.cut == 10].gain.sum()/n, contact=e.contact.sum()/n, touched=e.q.nunique(),
                open_slots=int(e.loc[e.cut == 10,"opens"].sum()), contact_slots=int(e.loc[e.cut == 10,"calls"].sum()),
                wins=int((d > 1e-14).sum()), losses=int((d < -1e-14).sum()),
                omit_best=z[:-1].mean(), omit_worst=z[1:].mean(),
                omit_best3=z[:-3].mean(), omit_worst3=z[3:].mean()))
    for name, items in [("comparison", summary), ("cuts", parts), ("units", units)]:
        frame = pd.DataFrame(items)
        frame.to_csv(OUT / f"{name}.csv", index=False)
        if name == "comparison":
            print(frame[frame.period.isin(["all","late","4","gap"])].round(7).to_string(index=False), flush=True)
        if name == "units":
            print(frame[(frame.model == "union") & frame.period.isin(["all","4","gap"])]
                  .round(7).to_string(index=False), flush=True)


def transfer(ev, qu):
    """Exact same-row, same-prefix comparison on the D4 displays."""
    rows, differences = [], []
    for model in ["union", "edge", "inside"]:
        f = ev[(ev.model == model) & ev.period.isin(["4", "gap"])].copy()
        q = qu[(qu.model == model) & qu.period.isin(["4", "gap"])]
        n = len(q)//2
        a = q.pivot(index="q", columns="period", values="delta")
        assert len(a) == n and np.isfinite(a).all().all()
        d = (a["gap"] - a["4"]).to_numpy()
        info = ci(d, np.ones(len(d)), q[q.period == "4"].set_index("q").loc[a.index,"component"])
        significant = 1e-14
        nonzero = a.abs() > significant
        agree = (a["4"] * a["gap"]) > 0
        differences.append(dict(model=model, n=n, d4=a["4"].mean(), gap=a["gap"].mean(),
            gap_minus_d4=d.mean(), low95=info["ci95"][0], high95=info["ci95"][1],
            shared=int(nonzero.all(axis=1).sum()), same_sign=int((nonzero.all(axis=1) & agree).sum()),
            only_d4=int((nonzero["4"] & ~nonzero["gap"]).sum()),
            only_gap=int((nonzero["gap"] & ~nonzero["4"]).sum())))
        f["common"] = f.duplicated(["cut","row","entering"], keep=False)
        f["band"] = np.where(f.cut == 10, "10", np.where(f.cut == 1, "1", "2-9"))
        f["direction"] = np.where(f.entering, "in", "out")
        # A matched move always contributes identically. Only unmatched moves can explain the drift.
        shared = f[f.common].groupby("period").gain.sum()
        assert abs(shared["gap"] - shared["4"]) < 2.e-14
        for keys, t in f.groupby(["period", "band", "direction", "common"]):
            rows.append(dict(model=model, period=keys[0], band=keys[1], direction=keys[2],
                             common=keys[3], n=n, events=len(t), changed=int((t.gain != 0).sum()),
                             gain=t.gain.sum()/n, contact=t.contact.sum()/n,
                             opens=int(t.opens.sum()), calls=int(t.calls.sum())))
    pd.DataFrame(rows).to_csv(OUT / "same_moves.csv", index=False)
    calc = pd.DataFrame(differences)
    calc.to_csv(OUT / "same_queries.csv", index=False)
    print(calc.round(7).to_string(index=False), flush=True)


def main():
    meta = original().set_index("query_index")
    values = [trace_day(k, meta) for k in ["0","1","2","3","4","gap"]]
    e, q = (pd.concat(v, ignore_index=True) for v in zip(*values))
    aggregate(e, q)
    transfer(e, q)
    write(OUT / "audit.json", dict(rows=len(e), names=list(SOURCES),
        inputs={p: digest(ROOT / p) for p in ["v234/trace.py","v178/edge.py","v223/rule.py",
             "v233/base.py","results_v233/manifest.json","results_v225/stack/gap.csv","results_v228/rescue/gap.csv"]}))


if __name__ == "__main__":
    main()
