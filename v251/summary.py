"""Cross-check paired changes and quantify influence and masking sensitivity."""
from v251.stack import OUT,freeze,np,pd,ANCHOR,ROOT


def load(path):
    return pd.read_csv(path,float_precision="round_trip",dtype={"period":str})


def main():
    freeze()
    actions=load(OUT/"contacts.csv")
    mask=load(OUT.parent/"masked.csv")
    results,concentration,interaction=[],[],[]
    for label,ref in [("v248","matched"),("v225","v225")]:
        d=load(OUT/f"vs_{label}.csv")
        for model in ["majority","double"]:
            periods=d[d.model==model].set_index("period")
            paired=actions[(actions.reference==ref)&(actions.model==model)].set_index("period")
            masked=mask[(mask.reference==label)&(mask.model==model)].set_index("period")
            delta=periods.delta
            folds=int((delta[[f"d3_{i}" for i in range(5)]]>0.).sum())
            ds={k:delta[k] for k in ("early","3","4","all","late")}
            ds["gap"]=paired.loc["gap","delta"]
            for period in ("all","late"):
                ds[f"weighted_{period}"]=periods.loc[period,"weighted_delta"]
            for period in ("late","gap"):
                ds[f"mask_{period}"]=masked.loc[period,"delta"]
            slope=paired.contact_delta
            success=(folds>=3 and min(ds.values())>0 and min(slope["all"],slope["late"])>=-1.e-14)
            results.append(dict(reference=label,model=model,pass_checks=success,folds=folds,**ds,
                contact_all=slope["all"],contact_late=slope["late"],contact_gap=slope["gap"]))
    old=load(ANCHOR/"per_query.csv.gz").set_index("query_index")
    for gap in (False,True):
        file="gap_query.csv.gz" if gap else "per_query.csv.gz"
        frame=load(OUT/file).set_index("query_index")
        prior=load(ANCHOR/file).set_index("query_index").loc[frame.index]
        before=load(ROOT/f"results_v240/order/{file}").set_index("query_index").loc[frame.index]
        guard=load(ROOT/f"results_v241/guard/{file}").set_index("query_index").loc[frame.index]
        np.testing.assert_array_equal(frame.matched,prior.penalty)
        if gap:
            assert (old.loc[frame.index,"day"]==4).all()
        for period,f in ([("gap",frame)] if gap else [
                ("all",frame),("early",frame[frame.day<3]),("late",frame[frame.day>=3]),
                ("3",frame[frame.day==3]),("4",frame[frame.day==4])]):
            alone=guard.loc[f.index,"double"]-before.loc[f.index,"demand"]
            extra=f.majority-f.matched
            rest=f.double-f.matched-extra-alone
            interaction.append(dict(period=period,n=len(f),double_only=alone.mean(),
                 majority_only=extra.mean(),together=(f.double-f.matched).mean(),
                 interaction=rest.mean(),changed_double=(alone.abs()>1.e-14).sum(),
                 changed_majority=(extra.abs()>1.e-14).sum(),
                 nonadditive=(rest.abs()>1.e-14).sum(),max_abs=rest.abs().max()))
            for name in ("majority","double"):
                d=np.sort((f[name]-f.matched).to_numpy())
                concentration.append(dict(period=period,model=name,n=len(d),delta=d.mean(),
                    remove_best=d[:-1].mean(),remove_top3=d[:-3].mean(),remove_top5=d[:-5].mean(),
                    remove_worst=d[1:].mean(),remove_worst3=d[3:].mean(),remove_worst5=d[5:].mean()))
    gate=pd.DataFrame(results)
    gate.to_csv(OUT.parent/"gate.csv",index=False)
    pd.DataFrame(concentration).to_csv(OUT/"influence.csv",index=False)
    pd.DataFrame(interaction).to_csv(OUT/"interaction.csv",index=False)
    print(gate.round(8).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
