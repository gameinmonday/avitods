"""Joint stress test for V40 only. Thin previous searches and censor recent individual-item view evidence."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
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
from v40 import implicit

OUT=ROOT/"results_v40/stress"
CUTS=(0,24,48,72,96)


def weights():
    days=np.load(ROOT/"cache/day_test.npy",mmap_mode="r")
    items=np.load(ROOT/"cache/item_test.npy",mmap_mode="r")
    ids,n=np.unique(days[items==0],return_counts=True)
    np.testing.assert_array_equal((ids-ids.min())*24,CUTS)
    return ids,n,n/n.sum()


def precompute(b,a,base):
    # These masked counts are local inputs only to V40; V39 and earlier models always use the originals.
    seen=a[:,8]>0
    hours=a[:,10]
    if not np.isfinite(hours[seen]).all() or np.any(hours[seen]<0):
        raise ValueError("Unknown elapsed time for a view used as evidence")
    prior=a[:,8].copy()
    scratch=a.copy()
    updates=[];coverage=[]
    for cut in CUTS:
        lost=seen&(hours<cut)
        scratch[:,8]=prior
        scratch[lost,8]=0
        delta=implicit.variants(b,scratch,base)["implicit"]
        if cut==0:
            np.testing.assert_array_equal(scratch[:,8],a[:,8])
        updates.append(delta)
        coverage.append(dict(cutoff_hours=cut,seen_before=int(seen.sum()),hidden_source_rows=int(lost.sum()),
                             remaining_source_rows=int((seen&~lost).sum()),rows_receiving_bonus=int((delta>0).sum()),
                             searches_receiving_bonus=int(np.logical_or.reduceat(delta>0,b.starts).sum())))
    np.testing.assert_array_equal(a[:,8],prior)
    return updates,coverage


def day_scores(day,release,archive,weights):
    b=u.Boundary(day,labels=True)
    raw_v22,x,names=u.make(b)
    dat=json.loads((ROOT/f"results_v24/transport/day{day}.json").read_text())["tilted"]
    if list(dat)!=["gap",*names]: raise ValueError("Incorrect date or coefficients")
    residual=u.linear_predict(np.zeros_like(raw_v22),x,np.array(list(dat.values())))
    del x;gc.collect()
    a=u.array(b)
    base=b.predict(.25)[0]
    base_z=u.standardize_by_query(b.d.group,base)
    bonus,cov=precompute(b,a,base)
    fresh=signals(a)["fresh"]
    offer=u.components(a,u.array(b,"offer_shape","v2/cache"))
    bulk,revisit=offer["bulk"],offer["revisit"]
    del offer
    model,model_sha=u.ckpt(day)
    clock=u.Clock(b,a)
    route=np.load(ROOT/"results_v27/domain/train.npy",mmap_mode="r")[b.d.group]<1
    m=u.PreparedNDCG(b.d.group,b.d.item,b.d.y)
    good=m.ideal>0
    qids=m.group_ids[good]
    col=lambda s:m.per_query(s)[good]
    fixed=col(b.blend99)
    ref=release[release.day==day].set_index("query_index").loc[qids].reset_index()
    np.testing.assert_allclose(fixed,ref.blend99,rtol=0,atol=2e-15)
    np.testing.assert_array_equal(route[b.starts][good],ref.pooled_odds<1)
    clusters=pd.read_csv(ROOT/"results_v21/audit/clusters.csv.gz",usecols=["query_index","component","day"]).set_index("query_index").loc[qids]
    np.testing.assert_array_equal(clusters.day,day)
    sum_scores=np.zeros((len(fixed),len(CUTS)))
    sum39=np.zeros(len(fixed));sum30=sum39.copy()
    missing={};reps=[]
    for rate in (1.,.42):
        count=1 if rate==1. else u.SPEC["seeds"]
        for rep in range(count):
            seed=u.SPEC["seed"]+113*day+rep
            mask=np.random.default_rng(seed).random(len(b.starts))<rate
            prev,valid,dt=u.prior_rows(clock,mask)
            old,_=clock.features(mask)
            data=u.network_features(b,a,prev,valid,dt,base,base_z)
            np.testing.assert_array_equal(base+old["selective"],data.v21)
            del old
            neural,_=u.neural_predict(data,model)
            if rate==1.:
                np.testing.assert_array_equal(neural,np.load(ROOT/f"results_v22/neural/pred_day{day}.npy",mmap_mode="r"))
                np.testing.assert_array_equal(raw_v22,data.v21+bulk+revisit)
            v27=np.where(route,data.v21+bulk+revisit+residual,neural+bulk+revisit)
            v30=v27+fresh
            def frozen(_b,_a):
                if _b is not b or _a is not a: raise ValueError("Different current slate")
                return prev,valid.copy(),dt
            with patch.object(intent,"previous",side_effect=frozen) as i1, patch.object(rewrite,"previous",side_effect=frozen) as i2:
                v39=v30+rewrite.variants(b,a,v30)["retain"]
                if (i1.call_count,i2.call_count)!=(1,1): raise ValueError("Exposure mask mismatch")
            n39=col(v39);n30=col(v30)
            if rate==1.:
                unmasked=col(v39+bonus[0])
                for name,values in (("implicit",unmasked),("v39",n39),("blend99",fixed)):
                    np.testing.assert_allclose(values,ref[name],rtol=0,atol=2e-15)
                    missing[name]=float(abs(values-ref[name]).max())
                continue
            # Score each frozen V40 scenario separately BEFORE averaging by test day or mask.
            new=np.column_stack([col(v39+update) for update in bonus])
            sum_scores+=new;sum39+=n39;sum30+=n30
            mix=new@weights
            reps.append(dict(day=day,replicate=rep,seed=seed,retained_fraction=float(mask.mean()),
                             historical_repeat_fraction=float(valid.mean()),mix_minus_v39=float(np.mean(mix-n39)),
                             mix_minus_v30=float(np.mean(mix-n30)),mix_minus_blend99=float(np.mean(mix-fixed)),
                             zero_cut_minus_v39=float((new[:,0]-n39).mean())))
    sum_scores/=u.SPEC["seeds"];sum39/=u.SPEC["seeds"];sum30/=u.SPEC["seeds"]
    target=archive["report"]["0.42"][f"day{day}"]["ndcg"]
    for name,estimate in (("v39",sum39.mean()),("v30",sum30.mean()),("blend99",fixed.mean())):
        np.testing.assert_allclose(estimate,target[name],rtol=0,atol=2e-15)
    out=pd.DataFrame(dict(day=day,component=clusters.component.to_numpy(),odds=ref.pooled_odds.to_numpy(),
                          v39=sum39,v30=sum30,blend99=fixed))
    for j,cut in enumerate(CUTS):
        out[str(cut)]=sum_scores[:,j]
    out["test_mix"]=sum_scores@weights
    np.testing.assert_allclose((out.test_mix-out.v39).mean(),np.mean([r["mix_minus_v39"] for r in reps]),rtol=0,atol=2e-15)
    print(day,"verified",len(out),"unmasked errors",missing,"42% test mixture",float((out.test_mix-out.v39).mean()),flush=True)
    return out,cov,reps,dict(unmasked_max_abs_error=missing,checks=len(out),mlp_sha256=model_sha,source_training_through=day-2)


def summary(p,scenario):
    target=p[scenario].to_numpy()
    groups=pd.MultiIndex.from_frame(p[["day","component"]])
    w=p.odds.clip(.2,5.).to_numpy()
    result={"n":len(p),"ndcg":float(target.mean()),"weighted_ndcg":float(np.average(target,weights=w))}
    for name in ("v39","v30","blend99"):
        base=p[name].to_numpy()
        diff=target-base
        result["vs_"+name]=dict(base=float(base.mean()),weighted_base=float(np.average(base,weights=w)),
                                raw=u.ci(diff,np.ones(len(w)),groups),weighted=u.ci(diff,w,groups),
                                winning_queries=int((diff>1e-14).sum()),losing_queries=int((diff< -1e-14).sum()))
    return result


def main():
    if not (intent.OUT/"train_modifiers.npy").is_file() or not (intent.OUT/"train_query.npy").is_file():
        raise ValueError("Missing frozen title/query encodings")
    OUT.mkdir(parents=True,exist_ok=True)
    dates,counts,w=weights()
    ref=pd.read_csv(ROOT/"results_v40/implicit/per_query.csv.gz",float_precision="round_trip",
                    usecols=["day","query_index","implicit","v39","blend99","pooled_odds"])
    archive=json.loads((ROOT/"results_v39/thinning/report.json").read_text())
    pieces=[];cov={};checks={};replicas=[]
    for day in (3,4):
        p,cover,reps,info=day_scores(day,ref,archive,w)
        pieces.append(p);cov[str(day)]=cover;checks[str(day)]=info
        replicas.extend(reps);gc.collect()
    both=pd.concat(pieces,ignore_index=True)
    report={};table=[]
    for name,s in (("day3",pieces[0]),("day4",pieces[1]),("late",both)):
        report[name]={}
        for cut in [str(c) for c in CUTS]+["test_mix"]:
            comp=summary(s,cut)
            report[name][cut]=comp
            for model in ("v39","v30","blend99"):
                data=comp["vs_"+model];raw=data["raw"];wgt=data["weighted"]
                table.append(dict(period=name,cutoff=cut,eligible=len(s),clusters=raw["clusters"],ndcg=comp["ndcg"],
                                  reference=model,baseline=data["base"],delta=raw["mean"],low95=raw["ci95"][0],high95=raw["ci95"][1],
                                  weighted_delta=wgt["mean"],weighted_low95=wgt["ci95"][0],weighted_high95=wgt["ci95"][1]))
    meta=dict(method="All scenarios retain the same current queries and 12 whole-history masks of 42% per date. Only the additional implicit branch forgets item-view evidence with known user_item_hours_since_view strictly below each cutoff; hidden items no longer count as seen inside this branch, so they may themselves receive a term bonus supported by other visible items. No evidence or features in V39 and downstream bases are censored by this extra rule.",
              aggregation="Average NDCG across masks inside each query, then average its five cutoff results using the query proportions (not impression proportions) of each test date. Paired t confidence intervals cluster by day and connected repeat component. Domain weights use V11 pooled odds clipped to [0.2,5]. The unobserved views of real test users cannot be reconstructed.",
              test_days=dates.tolist(),test_queries=counts.tolist(),test_day_weights=w.tolist(),cutoffs_hours=list(CUTS),
              seeds=u.SPEC["seeds"],seed_base=u.SPEC["seed"],checks=checks,evidence_counts=cov,
              peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
              v40_sha256=u.sha(ROOT/"v40/implicit.py"),v39_sha256=u.sha(ROOT/"v39/rewrite.py"),report=report)
    (OUT/"report.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    pd.DataFrame(table).to_csv(OUT/"summary.csv",index=False,float_format="%.17g")
    pd.DataFrame(replicas).to_csv(OUT/"replicate_summaries.csv",index=False,float_format="%.17g")
    print("late",json.dumps(report["late"]["test_mix"]),flush=True)


if __name__=="__main__":
    main()
