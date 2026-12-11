"""Audit the fixed window GBDT under a monotone compression of pCTR and by query-level pCTR spread."""
import os
for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import group_starts
from v19 import bench
from v15.metric_boundary import Boundary

OUT=ROOT/"results_v20/boost"


def inspect(part):
    cache=ROOT/"cache"
    names=json.loads((cache/"names.json").read_text())
    x=np.load(cache/f"X_{part}.npy",mmap_mode="r")
    g=np.load(cache/f"g_{part}.npy",mmap_mode="r")
    days=np.load(cache/f"day_{part}.npy",mmap_mode="r")
    p=x[:,names.index("pctr")].astype(float)
    compressed=.12+.35*p
    ranked=pd.Series(compressed).groupby(g,sort=False).rank(method="average",pct=True).to_numpy(np.float32)
    assert np.array_equal(ranked,x[:,names.index("pctr_pct")])
    starts=group_starts(g)
    sizes=np.diff(np.r_[starts,len(p)])
    mean=np.add.reduceat(p,starts)/sizes
    sd=np.sqrt(np.add.reduceat((p-np.repeat(mean,sizes))**2,starts)/sizes)
    query=pd.DataFrame({"query_index":g[starts],"day":days[starts],"pctr_mean":mean,"pctr_sd":sd})
    return query,{"impressions":len(p),"queries":len(query),"compressed_pct_mismatches":0,
                  "pct_transformation":"p' = 0.12 + 0.35*p, with unchanged ties",
                  "interpretation":"Ordinal GBDT inputs and residuals are invariant for a fixed incumbent candidate order. The upstream V15 model was not rescored on synthetic pCTR."}


def support(day):
    b=Boundary(day)
    d=b.d
    base,protected=b.predict(.25)
    pred=np.load(OUT/f"pred_day{day}.npy",mmap_mode="r")
    pos=np.arange(len(base))-np.repeat(b.starts,b.sizes)
    before=np.lexsort((d.item,-base,d.group));after=np.lexsort((d.item,-pred,d.group))
    np.testing.assert_array_equal(np.sort(before[pos<18]),np.sort(after[pos<18]))
    np.testing.assert_array_equal(before[pos>=18],after[pos>=18])
    np.testing.assert_array_equal(base[before[pos>=18]],pred[before[pos>=18]])
    mask=np.repeat(protected,b.sizes)
    np.testing.assert_array_equal(base[mask],pred[mask])
    return {"all_queries":len(b.sizes),"protected_v15_exchanges":int(protected.sum()),
            "top1_changes":int((before[b.starts]!=after[b.starts]).sum()),
            "top10_order_changes":int(np.logical_or.reduceat((pos<10)&(before!=after),b.starts).sum()),
            "top18_membership_preserved":True,"rank_19_and_below_scores_exact":True}


def main():
    train,train_check=inspect("train");test,test_check=inspect("test")
    threshold=float(train.loc[train.day<=2,"pctr_sd"].median())
    frame=pd.read_csv(OUT/"per_query.csv.gz",float_precision="round_trip").rename(columns={"window":"candidate"})
    frame=frame.merge(train[["query_index","day","pctr_sd"]],on=["query_index","day"],validate="one_to_one")
    assert len(frame)==31292
    profiles={str(day):{"median_within_query_sd":float(part.pctr_sd.median()),
                        "spread_of_query_means":float(part.pctr_mean.std(ddof=0))}
              for day,part in list(train.groupby("day"))+[("test",test)]}
    result={"checks":{"train":train_check,"test":test_check},"profiles":profiles,
            "original_pctr_sd_threshold_from_days_0_to_2":threshold,
            "late_subgroups":{label:bench.summary(late) for label,late in frame.loc[frame.day>=3].groupby(
                np.where(frame.loc[frame.day>=3,"pctr_sd"]<=threshold,"lower_sd","higher_sd"))},
            "rank_support":{str(i):support(i) for i in range(5)}}
    bench.write(OUT/"shift_check.json",result)
    print("pct_mismatches",train_check["compressed_pct_mismatches"],test_check["compressed_pct_mismatches"],"threshold",threshold)
    print("profiles",profiles)
    print("late_by_sd",{k:(v["n"],v["vs_v15"]["mean"]) for k,v in result["late_subgroups"].items()})

if __name__=="__main__":main()
