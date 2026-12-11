"""Replay the released V39 retain branch with shared whole-prior-search masks. Output only aggregates."""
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
from v27 import uncertainty as u
from v30.fresh import signals
from v31 import intent
from v39 import rewrite

OUT=ROOT/"results_v39/thinning"
MODELS=("v39","v30","v27","blend99")
RATES=(1.,.42)


def brief(frame):
    ndcg={name:float(frame[name].mean()) for name in MODELS}
    w=np.clip(frame.pooled_odds.to_numpy(),.2,5.)
    idx=pd.MultiIndex.from_frame(frame[["day","component"]])
    result=dict(n=len(frame),ndcg=ndcg,weighted_ndcg={name:float(np.average(frame[name],weights=w)) for name in MODELS})
    for name in MODELS[1:]:
        delta=(frame.v39-frame[name]).to_numpy()
        result["vs_"+name]=dict(raw=u.ci(delta,np.ones(len(w)),idx),weighted=u.ci(delta,w,idx),
                                winning_queries=int((delta>1e-14).sum()),losing_queries=int((delta< -1e-14).sum()))
    return result


def scores(day,release,old):
    b=u.Boundary(day,labels=True)
    v22full,x,features=u.make(b)
    coef=json.loads((ROOT/f"results_v24/transport/day{day}.json").read_text())["tilted"]
    if list(coef)!=["gap",*features]: raise ValueError("Wrong V24 checkpoint")
    adj=u.linear_predict(np.zeros_like(v22full),x,np.array(list(coef.values())))
    del x;gc.collect()
    a=u.array(b)
    fresh=signals(a)["fresh"]
    base=b.predict(.25)[0]
    base_z=u.standardize_by_query(b.d.group,base)
    clock=u.Clock(b,a)
    effects=u.components(a,u.array(b,"offer_shape","v2/cache"))
    bulk,revisit=effects["bulk"],effects["revisit"]
    del effects
    model,model_sha=u.ckpt(day)
    metric=u.PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=metric.ideal>0
    qids=metric.group_ids[ok]
    def rank(v): return metric.per_query(v)[ok]
    ref=release[release.day==day].set_index("query_index").loc[qids].reset_index()
    odds=np.load(ROOT/"results_v27/domain/train.npy",mmap_mode="r")
    row_route=odds[b.d.group]<1
    np.testing.assert_array_equal(row_route[metric.starts][ok],ref.pooled_odds<1)
    fixed=rank(b.blend99)
    np.testing.assert_allclose(ref.blend99,fixed,atol=2e-15,rtol=0)
    frames=[];reps=[]
    checked={}
    for rate in RATES:
        count=1 if rate==1. else u.SPEC["seeds"]
        draws=[]
        for rep in range(count):
            seed=u.SPEC["seed"]+113*day+rep
            mask=np.random.default_rng(seed).random(len(b.starts))<rate
            prev,valid,elapsed=u.prior_rows(clock,mask)
            established,original_mask=clock.features(mask)
            np.testing.assert_array_equal(valid,original_mask)
            inp=u.network_features(b,a,prev,valid,elapsed,base,base_z)
            np.testing.assert_array_equal(inp.v21,base+established["selective"])
            del established
            neural,_=u.neural_predict(inp,model)
            if rate==1.:
                np.testing.assert_array_equal(neural,np.load(ROOT/f"results_v22/neural/pred_day{day}.npy",mmap_mode="r"))
                np.testing.assert_array_equal(v22full,inp.v21+bulk+revisit)
            v27=np.where(row_route,inp.v21+bulk+revisit+adj,neural+bulk+revisit)
            v30=v27+fresh
            def same_previous(_b,_a):
                if _b is not b or _a is not a: raise ValueError("Wrong current slate")
                return prev,valid.copy(),elapsed
            with patch.object(intent,"previous",side_effect=same_previous) as p1, patch.object(rewrite,"previous",side_effect=same_previous) as p2:
                correction=rewrite.variants(b,a,v30)["retain"]
                if p1.call_count!=1 or p2.call_count!=1: raise ValueError("Unmatched exposure inputs")
            ranked=np.column_stack([rank(v30+correction),rank(v30),rank(v27),fixed])
            if rate==1.:
                for col,actual in (("retain",ranked[:,0]),("v30",ranked[:,1]),("blend99",ranked[:,3])):
                    np.testing.assert_allclose(actual,ref[col],rtol=0,atol=2e-15)
                    checked[col]=dict(n=len(ref),max_abs_error=float(abs(actual-ref[col]).max()))
            draws.append(ranked)
            reps.append(dict(day=day,retention=rate,replicate=rep,eligible=len(fixed),seed=seed,
                             retained_fraction=float(mask.mean()),exposure_fraction=float(valid.mean()),
                             retain_affected_rows=int((correction!=0).sum()),
                             retain_affected_queries=int(np.logical_or.reduceat(correction!=0,b.starts).sum()),
                             delta_vs_v30=float((ranked[:,0]-ranked[:,1]).mean()),
                             delta_vs_v27=float((ranked[:,0]-ranked[:,2]).mean()),
                             delta_vs_blend99=float((ranked[:,0]-ranked[:,3]).mean())))
        avg=np.mean(draws,axis=0)
        previous=old.loc[(old.day==day)&np.isclose(old.retention,rate)].set_index("query_index").loc[qids]
        np.testing.assert_allclose(avg[:,2],previous.v27,rtol=0,atol=2e-15)
        np.testing.assert_allclose(ref.pooled_odds,previous.pooled_odds,rtol=0,atol=1e-14)
        out=ref[["day","query_index","fold","pooled_odds"]].copy()
        out["component"]=previous.component.to_numpy()
        out["retention"]=rate
        out[list(MODELS)]=avg
        frames.append(out)
        print(day,rate,"n",len(ref),"vs V30",float((out.v39-out.v30).mean()),flush=True)
    return pd.concat(frames,ignore_index=True),reps,dict(last_mlp_training_day=day-2,mlp_sha256=model_sha,unmasked_archive=checked)


def main():
    for name in ("train_modifiers.npy","train_query.npy"):
        if not (intent.OUT/name).is_file(): raise FileNotFoundError(intent.OUT/name)
    OUT.mkdir(parents=True,exist_ok=True)
    release=pd.read_csv(ROOT/"results_v39/rewrite/per_query.csv.gz",float_precision="round_trip",
                        usecols=["query_index","day","fold","pooled_odds","retain","v30","blend99"])
    old=pd.read_csv(ROOT/"results_v27/uncertainty/per_query.csv.gz",float_precision="round_trip",
                    usecols=["query_index","day","retention","component","v27","pooled_odds"])
    parts=[];reps=[];checks={}
    for day in (3,4):
        frame,rs,meta=scores(day,release,old)
        parts.append(frame);reps.extend(rs);checks[str(day)]=meta
        gc.collect()
    x=pd.concat(parts,ignore_index=True)
    report={};table=[]
    for rate,f in x.groupby("retention"):
        subs={f"day{d}":g for d,g in f.groupby("day")}
        subs["late"]=f
        report[str(rate)]={}
        for period,g in subs.items():
            s=brief(g);report[str(rate)][period]=s
            for name in MODELS[1:]:
                c=s["vs_"+name]
                table.append(dict(retention=rate,period=period,reference=name,eligible=len(g),clusters=c["raw"]["clusters"],
                                  ndcg_v39=s["ndcg"]["v39"],ndcg_reference=s["ndcg"][name],delta=c["raw"]["mean"],
                                  ci95_lower=c["raw"]["ci95"][0],ci95_upper=c["raw"]["ci95"][1],
                                  weighted_delta=c["weighted"]["mean"],weighted_lower=c["weighted"]["ci95"][0],
                                  weighted_upper=c["weighted"]["ci95"][1],wins=c["winning_queries"],losses=c["losing_queries"]))
    data=dict(model="retain",source_sha256=u.sha(ROOT/"v39/rewrite.py"),seed_base=u.SPEC["seed"],
              history="Whole prior searches retained independently at 42%; twelve masks on each of days 3 and 4. Full current searches remain scored. V31/V39 receive the identical prior indices and a fresh valid-mask copy per call.",
              inference="Paired query-level outcomes after averaging over masks; connected components of earlier repeat links within day. Cluster t confidence intervals; V11 density ratios clipped to [0.2,5] for weighted results.",
              source_scores="V24 and V25 are reconstructed for each mask with the chronological frozen MLP and V24 coefficients; apply frozen V27 domain routing and the V30 current-impression freshness correction. Blend99 is invariant to these prior-exposure masks.",
              checks=checks,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,report=report)
    (OUT/"report.json").write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    pd.DataFrame(table).to_csv(OUT/"summary.csv",index=False,float_format="%.17g")
    pd.DataFrame(reps).to_csv(OUT/"replicate_summaries.csv",index=False,float_format="%.17g")
    print("late",json.dumps({k:v["late"] for k,v in report.items()}),flush=True)


if __name__=="__main__":
    main()
