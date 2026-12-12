"""Exploratory ranking checks restricted to D0–2. Include antithetic score perturbations."""
from v233.base import ROOT, np, pd, dataset, read, PreparedNDCG, verify, ANCHOR


def evaluate(b, s, m, proposals, policies, sigma=.06, reps=4):
    assert b.d.name in ["0","1","2"]
    touched = np.zeros(len(s), bool)
    for v in proposals.values():
        assert v.shape == s.shape and np.isfinite(v).all()
        touched |= v != 0.
    valid = m.ideal > 0
    q = np.logical_or.reduceat(touched,b.starts) & valid
    n = int(valid.sum())
    selected = np.flatnonzero(np.repeat(q,b.sizes))
    g = b.d.group[selected]
    item = b.d.item[selected]
    y = b.d.y[selected].astype(float)
    head = np.r_[0,np.flatnonzero(np.diff(g))+1]
    ranks = np.arange(len(g))-np.repeat(head,b.sizes[q])
    dcg = np.where(ranks < 10, 1./np.log2(2+ranks), 0.)
    ideal = m.ideal[q]
    def observe(order):
        label = y[order]
        return (np.add.reduceat(label*dcg,head)/ideal,
                np.add.reduceat(3*(label==3)*dcg,head)/ideal,
                np.sum((label == 3) & (ranks < 10)))
    rng = np.random.default_rng(23500 + int(b.d.name))
    shifts = [np.zeros(len(g))]
    for _ in range(reps):
        # Generate the same perturbation for any given candidate, including if another
        # experimental variant changes which slates have to be scored in this batch.
        z = sigma * rng.standard_normal(len(s))[selected]
        shifts.extend([z, -z])
    rows = []
    for rep, jitter in enumerate(shifts):
        scores = s[selected]+jitter
        old = np.lexsort((item,-scores,g))
        ref, contact, slots = observe(old)
        if not rep:
            np.testing.assert_allclose(ref,m.per_query(s)[q],atol=2.e-15,rtol=0.)
        for policy, (lo, hi) in policies.items():
            inside = (ranks >= lo) & (ranks < hi)
            take = old[inside]
            for label, adj in proposals.items():
                z = scores[take] + adj[selected[take]]
                changed = old.copy()
                changed[inside] = take[np.lexsort((item[take], -z, g[take]))]
                v, c, k = observe(changed)
                if hi <= 10:
                    assert k == slots
                delta = v-ref
                rows.append(dict(day=b.d.name, rep=rep, policy=policy, model=label, n=n,
                       touched=int(np.logical_or.reduceat((changed != old) & (ranks < 10),head).sum()),
                       slots=int(k-slots), gain=delta.sum(), contact=(c-contact).sum(),
                       wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    return rows


def compare(factory, folder, name, policies=None, **options):
    if policies is None:
        policies = dict(full=(0,10000), inside=(0,10), protected=(1,10), middle=(3,10))
    records = []
    for i in range(3):
        b, a, _ = dataset(i)
        s = read(str(i))
        verify(b, s, ANCHOR, "memory")
        m = PreparedNDCG(b.d.group,b.d.item,b.d.y)
        proposals = factory(b, a)
        records.extend(evaluate(b,s,m,proposals,policies,**options))
        print("checked",i,len(proposals),flush=True)
        del b,a,s,m,proposals
    t = pd.DataFrame(records)
    t.to_csv(folder/f"{name}_daily.csv",index=False)
    cols = ["model","policy"]
    base = t[t.rep==0]
    f = base.drop(columns=["day","rep"]).groupby(cols).sum()
    f["delta"] = f.gain/f.n
    f["direct"] = f.contact/f.n
    p = base.assign(daily=base.gain/base.n).pivot(index=cols, columns="day", values="daily")
    if t.rep.max() > 0:
        q = t[t.rep>0].groupby(cols+["rep"])[["gain","n"]].sum()
        r = (q.gain/q.n).groupby(cols)
        f["stress"] = r.mean()
        f["stress_min"] = r.min()
        f["positive_draws"] = r.agg(lambda x: (x>0).sum())
    table = f.join(p)
    table.to_csv(folder/f"{name}.csv")
    show = table.drop(columns=["n","gain","contact"])
    rates = [k for k in ("delta","direct","stress","stress_min","0","1","2") if k in show]
    show[rates] *= 1e6
    print(show.round(1).to_string(),flush=True)
