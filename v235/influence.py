"""Family and concentration audit of saved V235 or V236 predictions.

No query text or individual identifiers are exported. Each primary family uses
the broad regexes of V223, not the V235 parser under examination.
"""
import argparse
from v223.audit import Classifier
from v233.base import ROOT, np, pd, dataset, read, PreparedNDCG, observe, original
from v235.encode import OUT as PRICE, read as descriptors
from v235.rules import shifts


def query_classes():
    g = np.load(ROOT/"cache/g_train.npy",mmap_mode="r")
    first = np.r_[True, np.diff(g) != 0]
    start, clf = 0,Classifier()
    for frame in pd.read_csv(ROOT/"data/train.csv.gz",usecols=["query"],dtype=str,
                             keep_default_na=False,chunksize=50000):
        stop = start + len(frame)
        sl = slice(start,stop)
        if first[sl].any():
            clf(g[sl][first[sl]],frame["query"].to_numpy()[first[sl]])
        start = stop
    assert start == len(g) and len(clf.labels) == g.max()+1
    return np.array(clf.labels), np.array(clf.groups)


def scores(version,b,a,s,period):
    if version == 235:
        d = shifts(b,a,descriptors(b))
        return {k:s+d[k] for k in ["local","penalty","merge","agreed"]}
    if version == 236:
        from v236.trial import predict
        return predict(b,a,s,period=="gap")
    raise ValueError(version)


def summarize_day(out,version,part,cat,exact,meta):
    b,a,_ = dataset(4 if part=="gap" else int(part))
    s = read(part)
    m = PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok = m.ideal>0
    qid = m.group_ids[ok]
    file = out/("per_query.csv.gz" if part!="gap" else "gap_query.csv.gz")
    table = pd.read_csv(file,float_precision="round_trip").set_index("query_index").loc[qid]
    ref = observe(b,m,ok,s)
    pos = np.arange(len(s))-np.repeat(b.starts,b.sizes)
    before = np.lexsort((b.d.item, -s, b.d.group))
    grouped = np.repeat(np.cumsum(ok)-1,b.sizes)
    valid = np.repeat(ok,b.sizes)
    z = []
    for model,val in scores(version,b,a,s,part).items():
        now = observe(b,m,ok,val)
        np.testing.assert_allclose(now[:,0],table[model],atol=2.e-15,rtol=0.)
        gain,direct,opened,called = (now-ref).T
        after = np.lexsort((b.d.item,-val,b.d.group))
        active = (before!=after) & (pos<10) & valid
        oldrank, newrank = np.empty_like(pos),np.empty_like(pos)
        oldrank[before] = pos
        newrank[after] = pos
        touched = (np.minimum(oldrank,newrank)<10)&(oldrank!=newrank)&valid
        def count(rows):
            return np.bincount(grouped[rows],minlength=len(qid))
        improved = count(touched & (b.d.y==3)&(newrank<oldrank))
        worse = count(touched & (b.d.y==3)&(newrank>oldrank))
        changes = count(active)
        y = b.d.y.astype(float)
        first = (y[after[b.starts[ok]]]-y[before[b.starts[ok]]])*(1.-1./np.log2(3.))/m.ideal[ok]
        edge = (opened+3*called)/np.log2(11.)/m.ideal[ok]
        # Only the k=10 component of the prefix-gain decomposition is determined by
        # counts in the ten, every within-set change cancels at that cutoff.
        z.append(pd.DataFrame(dict(period=part,model=model,delta=gain,direct=direct,
            touch=changes>0,positions=changes,improved=improved,worse=worse,
            opened=opened,called=called,first=first,edge=edge,
            family=cat[qid],exact=exact[qid],component=meta.loc[qid,"component"].to_numpy(),
            category=a[b.starts[ok],3].astype(int))))
    print("verified",version,part,flush=True)
    return pd.concat(z,ignore_index=True)


def aggregate(t,folder):
    families,summary,influence = [],[],[]
    for period,days in [("all",list("01234")),("early",list("012")),("late",list("34")),
                        ("3",["3"]),("4",["4"]),("gap",["gap"])]:
        for model,x in t[t.period.isin(days)].groupby("model"):
            d = x.delta.to_numpy()
            n = len(x)
            sorted_gain = np.sort(d)
            top = np.abs(d).sum()
            summary.append(dict(period=period,model=model,n=n,touched=x.touch.sum(),
                changed_positions=x.positions.sum(),wins=int((d>1.e-14).sum()),losses=int((d< -1.e-14).sum()),
                delta=d.mean(),direct=x.direct.mean(),contacts_up=x.improved.sum(),contacts_down=x.worse.sum(),
                contact_slots=x.called.sum(),open_slots=x.opened.sum(),first=x["first"].mean(),
                edge=x.edge.mean(),middle=(x.delta-x["first"]-x.edge).mean(),
                without_best=sorted_gain[:-1].mean(),without_top3=sorted_gain[:-3].mean(),
                without_top5=sorted_gain[:-5].mean(),without_worst5=sorted_gain[5:].mean(),
                abs_top5_share=np.sort(np.abs(d))[-5:].sum()/top if top>0 else 0.))
            for key in ["family","category","exact","component"]:
                groups = x.groupby(["period",key] if key=="component" else key)
                vals = groups.delta.sum()
                excluded = (d.sum()-vals)/(n-groups.size())
                affected = (x.delta.abs()>1.e-14).groupby([x.period,x[key]] if key=="component" else x[key]).sum()
                absolute = vals.abs().sort_values(ascending=False)
                influence.append(dict(period=period,model=model,partition=key,n=n,
                    affected_groups=int((affected>0).sum()),total_groups=len(vals),
                    leave_one_min=excluded.min(),leave_one_max=excluded.max(),
                    best_contribution=vals.max()/n,worst_contribution=vals.min()/n,
                    abs_top5_share=absolute.iloc[:5].sum()/absolute.sum() if absolute.sum()>0 else 0.))
                if key != "family":
                    continue
                for name,r in groups:
                    if not r.touch.any():
                        continue
                    families.append(dict(period=period,model=model,family=name,n=len(r),
                        touched=r.touch.sum(),wins=int((r.delta>1e-14).sum()),losses=int((r.delta< -1e-14).sum()),
                        contribution=r.delta.sum()/n,without=excluded[name],
                        contact_contribution=r.direct.sum()/n,contacts_up=r.improved.sum(),
                        contacts_down=r.worse.sum(),open_slots=int(r.opened.sum()),contact_slots=int(r.called.sum())))
    folder.mkdir(exist_ok=True,parents=True)
    for k,data in dict(influence=influence,families=families,concentration=summary).items():
        pd.DataFrame(data).to_csv(folder/f"{k}.csv",index=False)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("version",type=int,choices=[235,236])
    ver = cli.parse_args().version
    folder = PRICE if ver==235 else ROOT/"results_v236/order"
    cats, exact = query_classes()
    meta = original().set_index("query_index")
    data = pd.concat([summarize_day(folder,ver,k,cats,exact,meta) for k in [*list("01234"),"gap"]])
    aggregate(data,folder.parent/"audit")
