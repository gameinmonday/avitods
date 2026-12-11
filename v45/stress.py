"""Apply frozen V45 and V41 catalogue corrections over the identically stressed V40; aggregate outputs only."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import gc
import json
from pathlib import Path
import resource
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from v40 import stress as s40
from v27 import uncertainty as u
from v30.fresh import signals
from v31 import intent
from v39 import rewrite
from v41 import template
from v45 import catalog

OUT=ROOT/"results_v45/stress"
NAMES=("v45_catalog","v41_global_only","v40","blend99")


def released():
    keys=["day","query_index"]
    def read(path,cols):
        return pd.read_csv(ROOT/path,usecols=keys+cols,float_precision="round_trip")
    a=read("results_v45/catalog/per_query.csv.gz",["catalog","v40","blend99","pooled_odds"])
    b=read("results_v41/title/per_query.csv.gz",["global_only"])
    return a.merge(b,on=keys,validate="one_to_one")


def calculate(day,ref,previous,w):
    b=u.Boundary(day,labels=True)
    v22,x,names=u.make(b)
    beta=json.loads((ROOT/f"results_v24/transport/day{day}.json").read_text())["tilted"]
    if list(beta)!=["gap",*names]: raise ValueError("Wrong temporal V24 model")
    residual=u.linear_predict(np.zeros_like(v22),x,np.array(list(beta.values())))
    del x;gc.collect()
    base=b.predict(.25)[0]
    base_z=u.standardize_by_query(b.d.group,base)
    a=u.array(b)
    bonus,_=s40.precompute(b,a,base)
    # These archived rules use past-date inventory snapshots, and their original seen-item factors.
    # Nothing in these arrays is refit, censored, or recalibrated when V40 item views are hidden.
    catalog_adj=catalog.variants(b,a,base)["catalog"]
    title_adj=template.variants(b,a,base)["global_only"]
    fresh=signals(a)["fresh"]
    offer=u.components(a,u.array(b,"offer_shape","v2/cache"))
    bulk,revisit=offer["bulk"],offer["revisit"]
    del offer
    clock=u.Clock(b,a);model,model_sha=u.ckpt(day)
    odds=np.load(ROOT/"results_v27/domain/train.npy",mmap_mode="r")
    routed=odds[b.d.group]<1
    metric=u.PreparedNDCG(b.d.group,b.d.item,b.d.y)
    eligible=metric.ideal>0
    qids=metric.group_ids[eligible]
    def rank(vector):
        return metric.per_query(vector)[eligible]
    arch=ref.loc[ref.day==day].set_index("query_index").loc[qids].reset_index()
    np.testing.assert_array_equal(routed[metric.starts][eligible],arch.pooled_odds<1)
    clusters=pd.read_csv(ROOT/"results_v21/audit/clusters.csv.gz",usecols=["day","query_index","component"]).set_index("query_index").loc[qids]
    np.testing.assert_array_equal(clusters.day,day)
    fixed=rank(b.blend99)
    np.testing.assert_allclose(fixed,arch.blend99,rtol=0,atol=2e-15)
    names=list(NAMES[:-1])
    sums=np.zeros((len(fixed),len(bonus),len(names)))
    replicas=[];errors={}
    unmasked=None
    for rate in (1.,.42):
        for j in range(1 if rate==1. else u.SPEC["seeds"]):
            seed=u.SPEC["seed"]+day*113+j
            mask=np.random.default_rng(seed).random(len(b.starts))<rate
            prior,valid,lag=u.prior_rows(clock,mask)
            inp=u.network_features(b,a,prior,valid,lag,base,base_z)
            neural,_=u.neural_predict(inp,model)
            if rate==1.:
                np.testing.assert_array_equal(inp.v21+bulk+revisit,v22)
                np.testing.assert_array_equal(neural,np.load(ROOT/f"results_v22/neural/pred_day{day}.npy",mmap_mode="r"))
            v30=np.where(routed,inp.v21+bulk+revisit+residual,neural+bulk+revisit)+fresh
            def cached(_b,_a):
                if _b is not b or _a is not a: raise ValueError("Inconsistent current list")
                return prior,valid.copy(),lag
            with patch.object(intent,"previous",side_effect=cached),patch.object(rewrite,"previous",side_effect=cached):
                v39=v30+rewrite.variants(b,a,v30)["retain"]
            out=np.empty((len(fixed),len(bonus),len(names)))
            for k,adj in enumerate(bonus if rate<1. else bonus[:1]):
                v40=v39+adj
                out[:,k,0]=rank(v40+catalog_adj)
                out[:,k,1]=rank(v40+title_adj)
                out[:,k,2]=rank(v40)
            if rate==1.:
                for k,n in enumerate(("catalog","global_only","v40")):
                    np.testing.assert_allclose(out[:,0,k],arch[n],rtol=0,atol=2e-15)
                    errors[n]=float(abs(out[:,0,k]-arch[n]).max())
                unmasked=out[:,0,:].copy()
            else:
                sums+=out
                mix=np.einsum("qkm,k->qm",out,w)
                replicas.append(dict(day=day,seed=seed,replicate=j,remaining_fraction=float(mask.mean()),
                    delta_v45_v40=float((mix[:,0]-mix[:,2]).mean()),delta_v45_v41=float((mix[:,0]-mix[:,1]).mean()),
                    delta_v45_blend99=float((mix[:,0]-fixed).mean())))
    sums/=u.SPEC["seeds"]
    mixed=np.einsum("qkm,k->qm",sums,w)
    def frame(scores):
        df=pd.DataFrame(scores,columns=names)
        df["blend99"]=fixed
        df["odds"]=arch.pooled_odds.to_numpy()
        df["component"]=clusters.component.to_numpy()
        df["day"]=day
        return df
    frames={"full":frame(unmasked),"test_mix":frame(mixed),**{str(c):frame(sums[:,k,:]) for k,c in enumerate(s40.CUTS)}}
    for cut in [str(c) for c in s40.CUTS]+["test_mix"]:
        if not np.allclose(frames[cut].v40.mean(),previous["report"][f"day{day}"][cut]["ndcg"],rtol=0,atol=2e-15):
            raise AssertionError("Stressed V40 differs from its previously fixed independent report")
    print(day,errors,"joint V45 drops to",float(mixed[:,0].mean()),"vs V40",float((mixed[:,0]-mixed[:,2]).mean()),"vs V41",float((mixed[:,0]-mixed[:,1]).mean()),flush=True)
    return frames,replicas,dict(n=len(fixed),unmasked_max_absolute_error=errors,mlp_checkpoint_sha256=model_sha)


def summary(frame):
    groups=pd.MultiIndex.from_frame(frame[["day","component"]])
    w=frame.odds.clip(.2,5.).to_numpy()
    means={n:float(frame[n].mean()) for n in NAMES}
    raw={"ndcg":means,"weighted_ndcg":{n:float(np.average(frame[n],weights=w)) for n in NAMES},"eligible":len(frame)}
    for n in ("v40","v41_global_only","blend99"):
        diff=(frame.v45_catalog-frame[n]).to_numpy()
        raw["vs_"+n]=dict(raw=u.ci(diff,np.ones(len(w)),groups),weighted=u.ci(diff,w,groups),
                            won=int((diff>1e-14).sum()),lost=int((diff< -1e-14).sum()))
    return raw


def main():
    for p in [catalog.OUT/"train.npy",template.OUT/"corrections_train.npy",intent.OUT/"train_modifiers.npy",intent.OUT/"train_query.npy"]:
        if not p.is_file(): raise FileNotFoundError(p)
    OUT.mkdir(parents=True,exist_ok=True)
    previous=json.loads((ROOT/"results_v40/stress/report.json").read_text())
    w=np.array(previous["test_day_weights"])
    np.testing.assert_array_equal(previous["cutoffs_hours"],s40.CUTS)
    assert abs(w.sum()-1)<1e-14
    ref=released();pieces={};reps=[];checks={}
    for d in (3,4):
        frames,sub,check=calculate(d,ref,previous,w)
        pieces[d]=frames;reps+=sub;checks[str(d)]=check
        gc.collect()
    report={};table=[]
    for key in pieces[3]:
        report[key]={}
        for window,df in (("day3",pieces[3][key]),("day4",pieces[4][key]),("late",pd.concat([pieces[3][key],pieces[4][key]],ignore_index=True))):
            r=summary(df);report[key][window]=r
            for n in ("v40","v41_global_only","blend99"):
                c=r["vs_"+n];raw=c["raw"];wg=c["weighted"]
                table.append(dict(scenario=key,period=window,reference=n,eligible=len(df),clusters=raw["clusters"],
                                  v45=r["ndcg"]["v45_catalog"],baseline=r["ndcg"][n],delta=raw["mean"],
                                  low95=raw["ci95"][0],high95=raw["ci95"][1],weighted_delta=wg["mean"],
                                  weighted_low95=wg["ci95"][0],weighted_high95=wg["ci95"][1],wins=c["won"],losses=c["lost"]))
    result=dict(model="V45 catalog",alternative="V41 global_only",history_snapshot="Both scorers use their original arrays from earlier dates; these remain unchanged for all replicas and cutoffs, including their existing item-interest factors.",
                sensitivity="Mask 42% retention of prior searches, identical across models; within V40 implicit only, obscure evidence of exact-item views more recent than each cutoff. Fixed aggregate uses the previously registered test-date proportions. Cannot reconstruct the actual hidden views or test labels.",
                statistics="Paired NDCG differences after averaging masks and test-day scenarios within each query; cluster-t intervals on connected components of full repeat graph within day; V11 weights clipped to [0.2,5].",
                scenario_full="100% history/0 hours item censorship; all other scenarios use 42% history retained.",
                source_verified=checks,cutoffs_hours=list(s40.CUTS),test_day_weights=w.tolist(),test_day_counts=previous["test_queries"],
                mask_seed_base=u.SPEC["seed"],masks_per_day=u.SPEC["seeds"],v45_cache_sha256=u.sha(catalog.OUT/"train.npy"),
                v41_cache_sha256=u.sha(template.OUT/"corrections_train.npy"),peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,report=report)
    (OUT/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    pd.DataFrame(table).to_csv(OUT/"summary.csv",index=False,float_format="%.17g")
    pd.DataFrame(reps).to_csv(OUT/"replicate_summaries.csv",index=False,float_format="%.17g")
    print("joint late",json.dumps(report["test_mix"]["late"]),flush=True)


if __name__=="__main__":
    main()
