"""Aggregate contact, opening and price movements after the V235 penalty."""
from v258.rule import np, ranks, NAMES
from v251.contacts import capture, combine, report
from v233.base import pd


def movements(b,m,a,state,demand,penalty,base,predictions):
    """Price change compares incoming and outgoing members of the final three."""
    ok = m.ideal>0
    use = np.repeat(ok,b.sizes)
    price = a[:,1].astype(float)
    ref = ranks(b,base)
    rowcount = lambda mask:int((mask&use).sum())
    count = lambda mask:int(np.logical_or.reduceat(mask,b.starts)[ok].sum())
    results=[]
    for name,val in predictions.items():
        rank = ranks(b,val)
        prelim = state.methods[name]
        changed = (ref!=rank)&(np.minimum(ref,rank)<10)
        before = (state.full!=prelim)&(np.minimum(state.full,prelim)<3)
        enters = (ref>=3)&(rank<3)
        exits = (ref<3)&(rank>=3)
        bad_price = np.logical_or.reduceat((enters|exits)&(price<=0),b.starts)
        valid = use&~np.repeat(bad_price,b.sizes)
        assert np.array_equal(np.add.reduceat(enters,b.starts,dtype=int),
                              np.add.reduceat(exits,b.starts,dtype=int))
        assert not np.any((state.old>=10)&(state.full!=state.old))
        promoted = (state.old>=3)&(demand>0)
        removed = promoted&(state.full<3)&(prelim>=3)
        spare = promoted&(state.full>=3)&(prelim<3)
        incoming = np.log(price[enters&valid]).sum()
        outgoing = np.log(price[exits&valid]).sum()
        results.append(dict(model=name,n=int(ok.sum()),original_entrants=rowcount(state.visitors),
             original_slates=count(state.visitors),pre_head_changes=count(before),
             reverted_promotion=rowcount(removed),substituted_promotion=rowcount(spare),
             changed_ten=count(changed),changed_three=count(changed&(np.minimum(ref,rank)<3)),
             changed_first=count((ref==0)&(rank!=0)),
             new_three=rowcount(enters),cheap_in=rowcount(enters&(demand>0)),
             cheap_out=rowcount(exits&(demand>0)),dear_in=rowcount(enters&(demand<0)),
             dear_out=rowcount(exits&(demand<0)),penalty_present=count(changed&(penalty<0)),
             priced_entries=int((enters&valid).sum()),difference_log_price=incoming-outgoing,
             ten_entries=rowcount((ref>=10)&(rank<10))))
    return results


def save(records,motion,folder):
    rows,levels,prices=[],[],[]
    movement=pd.DataFrame(motion)
    movement.to_csv(folder/"price_daily.csv",index=False)
    for period,keys in [*[(k,[k]) for k in records],("all",list("01234")),
                        ("early",list("012")),("late",list("34"))]:
        batch=combine(records,keys)
        for label,values in batch.scores.items():
            n=len(values)
            levels.append(dict(period=period,model=label,n=n,score=values[:,0].mean(),
                 direct=values[:,1].mean(),open_slots=int(values[:,2].sum()),
                 contact_slots=int(values[:,3].sum()),total_contacts=len(batch.idx)))
        for ref in ["v225","v248"]:
            for name in NAMES:
                info=report(batch.scores[ref],batch.scores[name],batch.ranks[ref],batch.ranks[name],
                            batch.idx,batch.ideal,batch.cluster)
                rows.append(dict(period=period,reference=ref,model=name,**info))
        t=movement[movement.period.isin(keys)].drop(columns="period").groupby("model").sum()
        t["price_ratio_minus_one"]=np.expm1(t.difference_log_price/t.priced_entries.clip(lower=1))
        prices.append(t.assign(period=period).reset_index())
    a=pd.DataFrame(rows)
    a.to_csv(folder/"contacts.csv",index=False)
    pd.DataFrame(levels).to_csv(folder/"absolute.csv",index=False)
    pd.concat(prices,ignore_index=True).to_csv(folder/"prices.csv",index=False)
    for ref in ("v225","v248"):
        check=pd.read_csv(folder/f"vs_{ref}.csv",dtype={"period":str},float_precision="round_trip")
        q=a[a.reference==ref].merge(check,on=["period","model"],suffixes=("","_ref"))
        np.testing.assert_allclose(q.delta,q.delta_ref,rtol=0.,atol=2.e-15)
    cols=["delta","open_delta","contact_delta"]
    v=a[(a.reference=="v248")&a.period.isin(["all","late","gap"])].copy()
    v[cols]*=1.e6
    print(v[["period","model",*cols,"open_slots","contact_slots","contact_up","contact_down"]]
          .round(2).to_string(index=False),flush=True)
