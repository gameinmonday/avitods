"""Diagnostic only. Did the proposed change preserve the contacts found in V251?"""
from v258.stack import (np,pd,ROOT,OUT,NAMES,freeze,dataset,score,changes,read,v225,
                        forecasts,PreparedNDCG,ordered)
from v258.rule import predictions,ranks


def one(key):
    gap=key=="gap"
    b,a,_=dataset(4 if gap else int(key))
    s=v225(key)
    actual=score(b,gap)
    demand=changes(a,read(key))["demand"]
    # Recover the V235 offset by recomputing V240 from continuous V225 scores.
    from v240.rules import order
    v240=ordered(b,s,order(b,s,{"demand":demand})["demand"])
    penalty=np.where(actual!=v240,-.10,0.)
    np.testing.assert_array_equal(v240+penalty,actual)
    methods,base,state=predictions(b,s,demand,penalty,forecasts(b,gap),ordered)
    np.testing.assert_array_equal(actual,base)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    qid=m.group_ids[ok]
    file="gap_query.csv.gz" if gap else "per_query.csv.gz"
    archived=pd.read_csv(OUT/file,float_precision="round_trip").set_index("query_index")
    i=np.flatnonzero(np.repeat(ok,b.sizes)&(b.d.y==3))
    old,initial,reference=state.old[i],state.full[i],ranks(b,base)[i]
    weight=3./np.repeat(m.ideal,b.sizes)[i]
    # The diagnostic class predates V258. A contact with no own V240 adjustment
    # originally stood at 2 or 3 and moved down in V240. No label enters ranking.
    target=(old<3)&(initial>old)&(demand[i]==0)
    def value(r):
        return np.where(r<10,weight/np.log2(2.+r),0.)
    rows=[]
    pairs=[]
    base_rank=ranks(b,base)
    price=a[:,1].astype(float)
    unit=np.log(np.where(price>0,price,1.))
    def total(value):
        return np.add.reduceat(value,b.starts)
    for name,val in methods.items():
        np.testing.assert_allclose(m.per_query(val)[ok],archived.loc[qid,name],atol=2.e-15,rtol=0.)
        after=ranks(b,val)
        rank=after[i]
        enters=(base_rank>=3)&(after<3)
        exits=(base_rank<3)&(after>=3)
        bad=np.logical_or.reduceat((enters|exits)&(price<=0),b.starts)
        touched=ok&~bad&(total(enters)>0)
        ratio=np.exp((total(enters*unit)[touched]-total(exits*unit)[touched])/total(enters)[touched])
        pairs.append(pd.DataFrame(dict(model=name,ratio=ratio,count=total(enters)[touched])))
        gained=value(rank)-value(reference)
        current=value(rank)-value(old)
        loss=value(initial)-value(old)
        row=dict(model=name,n=len(qid),contacts=int(target.sum()),original_loss=loss[target].sum(),
             earlier_gain=(value(reference)-value(old))[target].sum(),recovered=gained[target].sum(),
             effect_others=gained[~target].sum(),retained=current[target].sum(),
             restored=int((target&(rank<=old)).sum()),higher=int((target&(rank<reference)).sum()),
             lower=int((target&(rank>reference)).sum()),
             other_up=int((~target&(gained>0)).sum()),other_down=int((~target&(gained<0)).sum()))
        rows.append(row)
    print("verified",key,flush=True)
    return pd.DataFrame(rows),pd.concat(pairs,ignore_index=True)


def main():
    freeze()
    frames={k:one(k) for k in [*list("01234"),"gap"]}
    reference=pd.read_csv(OUT/"contacts.csv",dtype={"period":str},float_precision="round_trip")
    origin=pd.read_csv(ROOT/"results_v251/stack/mechanism.csv",dtype={"period":str},
                       float_precision="round_trip")
    result=[]
    prices=[]
    sensitivity=[]
    exposure=pd.read_csv(OUT/"prices.csv",dtype={"period":str},float_precision="round_trip")
    ordinary=pd.read_csv(OUT/"per_query.csv.gz",float_precision="round_trip").set_index("query_index")
    regular=pd.read_csv(ROOT/"results_v248/stack/per_query.csv.gz",float_precision="round_trip").set_index("query_index")
    ordinary["v248"]=regular.loc[ordinary.index,"penalty"]
    frozen=pd.read_csv(OUT/"gap_query.csv.gz",float_precision="round_trip").set_index("query_index")
    cold=pd.read_csv(ROOT/"results_v248/stack/gap_query.csv.gz",float_precision="round_trip").set_index("query_index")
    frozen["v248"]=cold.loc[frozen.index,"penalty"]
    for period,keys in [*[(k,[k]) for k in frames],("early",list("012")),
                        ("late",list("34")),("all",list("01234"))]:
        stats=pd.concat([frames[k][0] for k in keys]).groupby("model").sum()
        pairs=pd.concat([frames[k][1] for k in keys])
        for name,f in pairs.groupby("model"):
            z=exposure[(exposure.period==period)&(exposure.model==name)].iloc[0]
            assert z.priced_entries==f["count"].sum()
            avg=np.exp(np.average(np.log(f.ratio),weights=f["count"]))
            assert abs(avg-1.-z.price_ratio_minus_one)<1.e-12
            prices.append(dict(period=period,model=name,n_slates=len(f),n_positions=z.priced_entries,
                    median=f.ratio.median(),p10=f.ratio.quantile(.1),p90=f.ratio.quantile(.9),
                    dearer=(f.ratio>1.).sum(),equal=(f.ratio==1.).sum(),geomean=avg))
        q=frozen if period=="gap" else ordinary[ordinary.day.isin([int(k) for k in keys])]
        for name in NAMES:
            d=np.sort((q[name]-q.v248).to_numpy())
            sensitivity.append(dict(period=period,model=name,n=len(d),delta=d.mean(),
                  without_best=d[:-1].mean(),without_top3=d[:-3].mean(),without_top5=d[:-5].mean(),
                  without_worst=d[1:].mean(),without_bottom3=d[3:].mean(),without_bottom5=d[5:].mean()))
        for col in ("original_loss","earlier_gain","recovered","effect_others","retained"):
            stats[col]/=stats.n
        stats["increment"]=stats.recovered+stats.effect_others
        wanted=reference[(reference.reference=="v248")&(reference.period==period)].set_index("model")
        np.testing.assert_allclose(stats.increment,wanted.loc[stats.index,"contact_delta"],atol=1.e-15,rtol=0.)
        q=origin[(origin.period==period)&(origin.role=="other_down")].iloc[0]
        np.testing.assert_allclose(stats.original_loss,q.gain_near,atol=1.e-15,rtol=0.)
        assert (stats.contacts==q.near).all()
        result.append(stats.assign(period=period).reset_index())
    t=pd.concat(result,ignore_index=True)
    t.to_csv(OUT/"displaced.csv",index=False)
    pd.DataFrame(prices).to_csv(OUT/"price_distribution.csv",index=False)
    pd.DataFrame(sensitivity).to_csv(OUT/"sensitivity.csv",index=False)
    print(t[t.period.isin(["all","late"])].round(8).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
