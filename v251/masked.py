"""Recompute both V251 methods under each V225 mask. Match the archived V248 replicate."""
from v251.stack import OUT,ANCHOR,NAMES,freeze,combine,read,shifts,devices,changes,forecasts,np,pd
from v233.masked import CUTS,sample,report,scenarios


def factory(b,a,key,ix,small):
    prob=forecasts(b,key=="gap")[:,ix]
    p=shifts(b,a,devices(b))["penalty"][ix]
    rows=read("gap" if key=="gap" else key[1])[ix]
    demand={}
    for cut in CUTS:
        v=a[ix,:11].copy()
        v[(v[:,8]>0)&(v[:,10]<cut),8]=0
        demand[cut]=changes(v,rows)["demand"]
    return lambda s,h:combine(small,s,demand[h],p,prob)


def main():
    freeze()
    folder=OUT.parent/"checks"
    folder.mkdir(exist_ok=True,parents=True)
    data,meta={},{}
    for key in ["gap","d3","d4"]:
        data[key],meta[key]=sample(key,factory,OUT,NAMES)
        print("checked",key,flush=True)
    short,history=[],[]
    for key in ["gap","d3","d4","late"]:
        parts=[key] if key!="late" else ["d3","d4"]
        for model in ["v183",*NAMES]:
            q=np.concatenate([data[t][model] for t in parts],axis=1)
            totals,_=scenarios(q)
            full,stress=totals["full"],totals["test_mix"]
            delta=stress-full
            history.append(dict(period=key,model="v225" if model=="v183" else model,n=len(full),
                full=full[:,0].mean(),masked=stress[:,0].mean(),delta=delta[:,0].mean(),
                full_contact=full[:,1].mean(),masked_contact=stress[:,1].mean(),
                contact_delta=delta[:,1].mean(),open_delta=(delta[:,0]-delta[:,1]).mean(),
                full_slots=full[:,3].sum(),masked_slots=stress[:,3].sum(),
                contact_slots=delta[:,3].sum(),open_slots=delta[:,2].sum()))
        for reference in ["v225","v248"]:
            if reference=="v225":
                inputs,names,suffix=data,NAMES,""
            else:
                inputs={k:dict(f,v183=f["matched"]) for k,f in data.items()}
                names,suffix=NAMES[1:],"_vs_v248"
            runs,reps=report(inputs,meta,names,parts)
            table=pd.DataFrame(runs).rename(columns={"v183":reference})
            draws=pd.DataFrame(reps).rename(columns={"v183":reference})
            if reference=="v225":
                for new,tag,index in [(table,"","scenario"),(draws,"_masks","rep")]:
                    path=ANCHOR.parent/f"checks/{key}{tag}.csv"
                    old=pd.read_csv(path,dtype={index:str},float_precision="round_trip")
                    a=new[new.model=="matched"].copy()
                    a[index]=a[index].astype(str)
                    z=old[old.model=="penalty"].set_index(index)
                    for col in ["ndcg","delta","weighted","contact_delta","open_slots","contact_slots"]:
                        np.testing.assert_allclose(a[col],z.loc[a[index],col],atol=2.e-14,rtol=0.)
            table.to_csv(folder/f"{key}{suffix}.csv",index=False)
            draws.to_csv(folder/f"{key}_masks{suffix}.csv",index=False)
            for name in names:
                record=table[(table.model==name)&(table.scenario=="test_mix")].iloc[0].to_dict()
                draws_for_method=draws[draws.model==name].delta
                assert len(draws_for_method)==12
                short.append(dict(reference=reference,period=key,positive=int((draws_for_method>0).sum()),
                    worst=draws_for_method.min(),best=draws_for_method.max(),**record))
    t=pd.DataFrame(short)
    t.to_csv(OUT.parent/"masked.csv",index=False)
    pd.DataFrame(history).to_csv(OUT.parent/"history.csv",index=False)
    cols=["delta","weighted","contact_delta"]
    t[cols]*=1.e6
    print(t[["reference","period","model","positive",*cols]].round(2).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
