"""Reapply V240 changes to masked V225, with every V248 control vector checked."""
from v258.stack import (OUT,NAMES,freeze,np,pd,read,devices,changes,shifts,forecasts,
                        digest,json,predictions,ordered)
from v233.base import CACHE as ORIGINAL, OUT as SOURCE
from v250.masked import CUTS,evaluate
from v250.base import ANCHOR


def factory(b,a,key,ix,small):
    prob=forecasts(b,key=="gap")[:,ix]
    penalty=shifts(b,a,devices(b))["penalty"][ix]
    rows=read("gap" if key=="gap" else key[1])[ix]
    path=ORIGINAL/f"{key}_views.npy"
    assert digest(path)==json.loads((SOURCE/f"{key}_views.json").read_text())["sha256"]
    mat=np.load(path,mmap_mode="r")
    demand={}
    for cut in CUTS:
        v=a[ix,:11].copy()
        v[(v[:,8]>0)&(v[:,10]<cut),8]=0
        demand[cut]=changes(v,rows)["demand"]
    counter=iter(enumerate(mat))
    def predict(s248,cut):
        i,s225=next(counter)
        assert cut==(CUTS[(i-1)%len(CUTS)] if i else 0)
        methods,match,_=predictions(small,s225,demand[cut],penalty,prob,ordered)
        np.testing.assert_array_equal(match,s248)
        if i==len(mat)-1:
            print("verified",key,len(mat),flush=True)
        return methods
    return predict


def main():
    freeze()
    evaluate(OUT,NAMES,factory)
    checks=OUT.parent/"checks"
    summary=[]
    for period in ["d3","d4","late","gap"]:
        for suffix,idx in [("","scenario"),("_masks","rep")]:
            file=f"{period}{suffix}.csv"
            types={idx:str}
            old=pd.read_csv(ANCHOR.parent/"checks"/file,dtype=types,float_precision="round_trip")
            ref=old[old.model=="penalty"].set_index(idx)
            data=pd.read_csv(checks/file,dtype=types,float_precision="round_trip")
            # Mean differences relative to V225 are obtained by adding paired V248
            # increments under the exact same mask. Do not copy intervals to this new baseline.
            np.testing.assert_allclose(data.v248,ref.loc[data[idx],"ndcg"],atol=2.e-15,rtol=0.)
            cols=["delta","weighted","contact_delta","open_delta","contact_slots","open_slots"]
            full=data[[idx,"model","ndcg",*cols]].copy()
            full["v225"]=ref.loc[data[idx],"v225"].to_numpy()
            for col in cols:
                full[col]+=ref.loc[data[idx],col].to_numpy()
            np.testing.assert_allclose(full.ndcg-full.v225,full.delta,atol=2.e-15,rtol=0.)
            full.to_csv(checks/f"{period}{suffix}_vs_v225.csv",index=False)
            if suffix:
                for reference,table in [("v248",data),("v225",full)]:
                    for model,x in table.groupby("model"):
                        assert len(x)==12
                        summary.append(dict(reference=reference,period=period,model=model,
                            positive=int((x.delta>0).sum()),worst=x.delta.min(),best=x.delta.max(),
                            **x[cols].mean().to_dict()))
    pd.DataFrame(summary).to_csv(OUT.parent/"masked.csv",index=False)


if __name__=="__main__":
    main()
