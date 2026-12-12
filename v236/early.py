"""Select prefix length and degree of V6 approval using only D0–2."""
from v236.context import OUT, np, pd, dataset, inputs, read, verify, ANCHOR, PreparedNDCG
from v236.policy import assemble, checks
from v200.evaluate import compact

CHOICES = {"all":[3,0], "set":[0,4]}
for h in (1,3):
    for votes,name in enumerate(["rescue","majority","strict","stable"],1):
        CHOICES[f"{name}{h}"] = [h,votes]
OFFSETS = ["local","penalty","merge"]


def evaluate(b,s,m,delta,prob):
    assert b.d.name in ["0","1","2"]
    use = np.logical_or.reduce([delta[k] != 0 for k in OFFSETS])
    valid = m.ideal > 0
    q = np.logical_or.reduceat(use,b.starts) & valid
    small,ix = compact(b,q)
    head = small.starts
    ranks = np.arange(len(ix))-np.repeat(head,small.sizes)
    dcg = np.where(ranks < 10,1./np.log2(2.+ranks),0.)
    ideal = m.ideal[q]
    n = int(valid.sum())
    y = b.d.y[ix].astype(float)
    def observe(order):
        label = y[order]
        return (np.add.reduceat(label*dcg,head)/ideal,
                np.add.reduceat(3*(label==3)*dcg,head)/ideal,
                np.sum((label == 3) & (ranks < 10)))
    rng = np.random.default_rng(23500 + int(b.d.name))
    shifts = [np.zeros(len(ix))]
    for _ in range(4):
        z = .06*rng.standard_normal(len(s))[ix]
        shifts.extend([z, -z])
    rows = []
    for rep,jitter in enumerate(shifts):
        base = s[ix]+jitter
        old = np.lexsort((small.d.item,-base,small.d.group))
        ref,contact,slots = observe(old)
        if not rep:
            np.testing.assert_allclose(ref,m.per_query(s)[q],atol=2e-15,rtol=0.)
        destination = np.repeat(head,small.sizes)
        for label in OFFSETS:
            values = assemble(small,base,delta[label][ix],prob[:,ix],CHOICES)
            for policy,rank in values.items():
                changed = np.empty_like(old)
                changed[destination-rank.astype(int)] = np.arange(len(old))
                v,c,k = observe(changed)
                if policy == "all":
                    current = k
                assert k == current
                effect=v-ref
                rows.append(dict(day=b.d.name, rep=rep, policy=policy, model=label, n=n,
                    touched=int(np.logical_or.reduceat((changed != old) & (ranks < 10),head).sum()),
                    gain=effect.sum(),slots=int(k-slots),contact=(c-contact).sum(),
                    wins=int((effect>1e-14).sum()),losses=int((effect< -1e-14).sum())))
    return rows


def main():
    checks()
    OUT.mkdir(exist_ok=True,parents=True)
    records = []
    for day in range(3):
        b,a,_ = dataset(day)
        s = read(str(day))
        verify(b,s,ANCHOR,"memory")
        m = PreparedNDCG(b.d.group,b.d.item,b.d.y)
        records.extend(evaluate(b,s,m,*inputs(b,a)))
        print("checked",day,flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(OUT/"screen_daily.csv",index=False)
    former = pd.read_csv(OUT.parents[1]/"results_v235/roles/confirm_daily.csv")
    f = former[(former.policy=="full") & former.model.isin(OFFSETS)]
    cols = ["model","day","rep"]
    fields = cols + ["gain","contact","slots","wins","losses"]
    new = frame[frame.policy=="all"].copy()
    new.day = new.day.astype(int)
    pd.testing.assert_frame_equal(new[fields].sort_values(cols).reset_index(drop=True),
        f[fields].sort_values(cols).reset_index(drop=True),atol=1.e-13,rtol=0.)
    group = ["model","policy"]
    base = frame[frame.rep==0]
    table = base.drop(columns=["day","rep"]).groupby(group).sum()
    table["delta"] = table.gain/table.n
    table["direct"] = table.contact/table.n
    daily = base.assign(daily=base.gain/base.n).pivot(index=group,columns="day",values="daily")
    z = frame[frame.rep>0].groupby(group+["rep"])[["gain","n","contact"]].sum()
    r = (z.gain/z.n).groupby(group)
    table["stress"] = r.mean()
    table["stress_min"] = r.min()
    table["stress_direct"] = (z.contact/z.n).groupby(group).mean()
    table["positive_draws"] = r.agg(lambda x: (x>0).sum())
    table = table.join(daily)
    table.to_csv(OUT/"screen.csv")
    show = table.drop(columns=["n","gain","contact"])
    rates = ["delta","direct","stress","stress_min","stress_direct","0","1","2"]
    show[rates] *= 1e6
    print(show.round(1).to_string())


if __name__ == "__main__":
    main()
