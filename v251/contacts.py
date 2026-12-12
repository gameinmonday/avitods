"""Account for every retained, moved, added or lost contact in the first ten."""
from types import SimpleNamespace as NS
from v233.base import np,pd,ci


def capture(b,m,ok,scores,states,group):
    pos = np.arange(len(b.d.group))-np.repeat(b.starts,b.sizes)
    eligible = np.repeat(ok,b.sizes)
    active = (b.d.y==3) & eligible
    qindex = np.repeat(np.cumsum(ok)-1,b.sizes)[active]
    ranks = {}
    for k,s in states.items():
        rank = np.empty(len(s),int)
        order = np.lexsort((b.d.item,-s,b.d.group))
        rank[order] = pos
        ranks[k] = rank[active]
        discounts = np.where(rank[active]<10,3./np.log2(2.+rank[active]),0.)
        direct = np.bincount(qindex,weights=discounts/m.ideal[ok][qindex],minlength=int(ok.sum()))
        np.testing.assert_allclose(direct,scores[k][:,1],atol=1.e-15,rtol=0.)
    return NS(qid=m.group_ids[ok],cluster=group,scores=scores,ranks=ranks,
              idx=qindex,ideal=m.ideal[ok],keys=list(states))


def combine(obs,keys):
    choose=[obs[k] for k in keys]
    count=[len(t.qid) for t in choose]
    head=np.cumsum(count)-count
    cluster=pd.MultiIndex.from_arrays([np.repeat(keys,count),np.concatenate([x.cluster for x in choose])])
    scores={name:np.vstack([x.scores[name] for x in choose]) for name in choose[0].keys}
    ranks={name:np.concatenate([x.ranks[name] for x in choose]) for name in choose[0].keys}
    return NS(scores=scores,ranks=ranks,keys=choose[0].keys,cluster=cluster,
              idx=np.concatenate([x.idx+h for x,h in zip(choose,head)]),
              ideal=np.concatenate([x.ideal for x in choose]))


def report(before,after,old,new,idx,ideal,cluster):
    gain,direct,opened,called = (after-before).T
    n=len(gain)
    contact_change=np.where(new<10,3./np.log2(2.+new),0.)-np.where(old<10,3./np.log2(2.+old),0.)
    contributions=contact_change/ideal[idx]
    np.testing.assert_allclose(np.bincount(idx,weights=contributions,minlength=n),direct,rtol=0.,atol=2.e-15)
    enters=(old>=10)&(new<10)
    exits=(old<10)&(new>=10)
    assert int(enters.sum()-exits.sum())==int(called.sum())
    inside=(old<10)&(new<10)
    up=inside&(new<old)
    down=inside&(new>old)
    limits=ci(direct,np.ones(n),cluster)["ci95"]
    return dict(n=n,delta=gain.mean(),open_delta=(gain-direct).mean(),contact_delta=direct.mean(),
        contact_low95=limits[0],contact_high95=limits[1],contact_gain=contributions[contributions>0].sum()/n,
        contact_loss=contributions[contributions<0].sum()/n,contact_slots=int(called.sum()),
        contact_entries=int(enters.sum()),contact_exits=int(exits.sum()),contact_up=int(up.sum()),
        contact_down=int(down.sum()),open_slots=int(opened.sum()),wins=int((gain>1.e-14).sum()),
        losses=int((gain< -1.e-14).sum()),contact_wins=int((direct>1.e-14).sum()),
        contact_losses=int((direct< -1.e-14).sum()))


def save(obs,folder):
    rows,levels,transfer=[],[],[]
    contrasts=[("v225","v240"),("v225","v241"),("v225","matched"),("v225","majority"),
               ("v225","double"),("v240","matched"),("v240","majority"),("v241","double"),
               ("matched","majority"),("matched","double"),("majority","double")]
    for period,keys in [*[(k,[k]) for k in [*list("01234"),"gap"]],
            ("early",list("012")),("late",list("34")),("all",list("01234"))]:
        batch=combine(obs,keys)
        for label,values in batch.scores.items():
            n=len(values)
            levels.append(dict(period=period,model=label,n=n,score=values[:,0].mean(),
                 direct=values[:,1].mean(),open_slots=int(values[:,2].sum()),
                 contact_slots=int(values[:,3].sum()),total_contacts=len(batch.idx)))
        for ref,model in contrasts:
            info=report(batch.scores[ref],batch.scores[model],batch.ranks[ref],batch.ranks[model],
                        batch.idx,batch.ideal,batch.cluster)
            rows.append(dict(period=period,reference=ref,model=model,**info))
    regular, gap = obs["4"],obs["gap"]
    for field in ("idx","ideal","qid","cluster"):
        np.testing.assert_array_equal(getattr(regular,field),getattr(gap,field))
    for label in regular.keys:
        info=report(regular.scores[label],gap.scores[label],regular.ranks[label],gap.ranks[label],
                    gap.idx,gap.ideal,gap.cluster)
        transfer.append(dict(model=label,**info))
    a=pd.DataFrame(rows)
    a.to_csv(folder/"contacts.csv",index=False)
    pd.DataFrame(levels).to_csv(folder/"absolute.csv",index=False)
    pd.DataFrame(transfer).to_csv(folder/"gap_vs_d4.csv",index=False)
    for name,key in [("v248","matched"),("v225","v225"),("v240","v240"),("v241","v241")]:
        ref=pd.read_csv(folder/f"vs_{name}.csv",dtype={"period":str},float_precision="round_trip")
        q=a[(a.reference==key)&a.model.isin(["majority","double"])]
        check=q.merge(ref,on=["period","model"],suffixes=("","_ref"))
        np.testing.assert_allclose(check.delta,check.delta_ref,rtol=0.,atol=2.e-15)
    r=a[a.period.isin(["late","all","gap"]) & a.model.isin(["majority","double"]) &
        a.reference.isin(["matched","v225"])].copy()
    cols=["delta","open_delta","contact_delta"]
    r[cols]*=1.e6
    print(r[["period","reference","model",*cols,"open_slots","contact_slots",
             "contact_entries","contact_exits","contact_up","contact_down"]].round(2).to_string(index=False),flush=True)
