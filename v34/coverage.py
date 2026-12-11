"""Summarize released fashion-size backtest coverage on eligible searches and real query ranges."""
from collections import Counter

import numpy as np
import pandas as pd

from v34.style import CATS, KINDS, OUT, ROOT, parse, write

def audit():
    f=pd.read_csv(OUT/"per_query.csv.gz",usecols=["query_index","day","v30","style"])
    g=np.load(ROOT/"cache/g_train.npy",mmap_mode="r")
    starts=np.r_[0,np.flatnonzero(np.diff(g))+1]
    category=np.load(ROOT/"cache/X_train.npy",mmap_mode="r")[starts,3]
    idx=f.query_index.to_numpy()
    np.testing.assert_array_equal(g[starts][idx],idx)
    a=np.load(OUT/"evidence_train.npy",mmap_mode="r")
    masks=dict(scope=np.isin(category[idx],CATS))
    for k,rows in {"requested_size":a[:,5]>0,"comparable_size":a[:,3]!=0,"size_match":a[:,3]>0,"size_conflict":a[:,3]<0,
                   "comparable_gender":a[:,1]!=0,**{name:a[:,4]==i for i,name in enumerate(KINDS)}}.items():
        masks[k]=np.maximum.reduceat(rows,starts)[idx]
    value=a[:,0]+a[:,1]
    span=np.maximum.reduceat(value,starts)-np.minimum.reduceat(value,starts)
    masks["nonconstant_correction"]=span[idx]>1e-9
    masks["ndcg_changed"]=(np.abs(f["v30"]-f["style"])>1e-14).to_numpy()
    def counts(sel):
        return {"eligible":int(sel.sum()),**{k:int(v[sel].sum()) for k,v in masks.items()}}
    out={str(d):counts(f.day.to_numpy()==d) for d in range(5)}
    out["all"]=counts(np.ones(len(f),dtype=bool))

    # Only the first row per raw query is sampled. Ranges and types count searches,
    # without using how titles scored; two systems can appear on the same query.
    eligible=set(idx); offset=0;types={}; mult=Counter();single=Counter()
    for batch in pd.read_csv(ROOT/"data/train.csv.gz",usecols=["category","query"],keep_default_na=False,chunksize=120000):
        lo,hi=np.searchsorted(starts,[offset,offset+len(batch)])
        part=batch.iloc[starts[lo:hi]-offset]
        for j,(q,c) in enumerate(zip(part["query"],part["category"]),lo):
            if j not in eligible or c not in CATS:continue
            p=parse(q,c)
            for name,v in p.sizing.items():
                types.setdefault(name,Counter()).update(v)
                if len(v)>1:mult[name]+=1
                else:single[name]+=1
        offset+=len(batch)
    sizes={k:dict(min=min(vals),max=max(vals),top=[[num,n] for num,n in vals.most_common(6)],multiple=mult[k],single=single[k]) for k,vals in types.items()}
    write(OUT/"coverage_eligible.json",{"by_day":out,"query_sizes":sizes})

if __name__=="__main__":audit()
