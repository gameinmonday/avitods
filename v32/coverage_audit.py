"""Unlabelled diagnostics for query consistency and interpretation of location codes."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from v9.history_shift import keys
from v19.bench import write

OUT=ROOT/"results_v32/history"

def main():
    ids=pd.factorize(np.r_[keys("train"),keys("test")],sort=False)[0]
    days=np.r_[np.load(ROOT/"cache/day_train.npy"),np.load(ROOT/"cache/day_test.npy")]
    arrs=[np.load(ROOT/f"cache/X_{part}.npy",mmap_mode="r") for part in ("train","test")]
    loc=np.concatenate([z[:,4] for z in arrs])
    price=np.concatenate([z[:,1] for z in arrs])
    last_loc=np.full(ids.max()+1,np.nan)
    last_price=np.full(ids.max()+1,np.nan)
    diags={}
    for d in np.unique(days):
        pos=np.flatnonzero(days==d);k=ids[pos]
        prior=last_loc[k];cur=loc[pos]
        ok=np.isfinite(prior)&np.isfinite(cur)
        stable_price=(last_price[k]==price[pos])&np.isfinite(price[pos])
        same=prior==cur
        diags[str(d)]=dict(rows=len(pos),with_unambiguous_prior_location=int(ok.sum()),changed=int((ok&~same).sum()),
                          price_unchanged_locations_changed=int((ok&stable_price&~same).sum()),price_unchanged_prior_location_known=int((ok&stable_price).sum()),
                          distinct_location_codes=int(len(np.unique(cur[np.isfinite(cur)]))))
        uni,inv=np.unique(k,return_inverse=True)
        for vec,table in ((cur,last_loc),(price[pos],last_price)):
            lo=np.full(len(uni),np.inf);hi=np.full(len(uni),-np.inf)
            np.minimum.at(lo,inv,vec);np.maximum.at(hi,inv,vec)
            table[uni]=np.where(np.isfinite(lo)&(lo==hi),lo,np.nan)
    physical={}
    for a,part in zip(arrs,("train","test")):
        g=np.load(ROOT/f"cache/g_{part}.npy",mmap_mode="r")
        offset=0;old="";before=-1;nc=0;multi=set()
        for df in pd.read_csv(ROOT/f"data/{part}.csv.gz",usecols=["query","location_id"],dtype={"query":str},keep_default_na=False,chunksize=100000):
            end=offset+len(df);sl=slice(offset,end);qid=g[sl]
            rawloc=pd.to_numeric(df.location_id,errors="coerce").to_numpy(dtype=np.float32)
            np.testing.assert_array_equal(rawloc,a[sl,4])
            q=df["query"].str.casefold().str.replace(r"\s+"," ",regex=True).str.strip().to_numpy()
            diff=(q[1:]!=q[:-1])&(qid[1:]==qid[:-1])
            if before==qid[0] and old!=q[0]: multi.add(int(qid[0]))
            multi.update(qid[1:][diff].tolist());nc+=int(diff.sum())
            before=qid[-1];old=q[-1];offset=end
        starts=np.r_[0,np.flatnonzero(g[:-1]!=g[1:])+1]
        sizes=np.diff(np.r_[starts,len(g)])
        v=a[:,4]
        minval=np.minimum.reduceat(np.where(np.isfinite(v),v,np.inf),starts)
        maxval=np.maximum.reduceat(np.where(np.isfinite(v),v,-np.inf),starts)
        physical[part]=dict(raw_location_equals_cached=True,queries=len(starts),
                           query_text_changes_within_group_count=len(multi),
                           searches_all_rows_same_location_code=int(np.sum(minval==maxval)),multirow_searches=int(np.sum(sizes>1)),
                           multirow_searches_one_location=int(np.sum((minval==maxval)&(sizes>1))))
    write(OUT/"location_and_query_audit.json",dict(days=diags,source=physical))
    print(physical); print(diags['4']);print(diags['8'])
if __name__=="__main__": main()
