"""Reconstruct D3/D4 with fixed gate, fixed MLP and 12 whole-prior-search masks; query-cluster confidence intervals."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"
import gc
import hashlib
import json
from pathlib import Path
import resource
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, standardize_by_query
from v15.metric_boundary import Boundary
from v19.bench import array
from v19.offer import components
from v20.recent import correction
from v21.fatigue import additions
from v21.thinning import Clock, SPEC
from v22.neural_strength import CFG,HASH,Strength,Source,predict as neural_predict,torch
from v24.transport import make,pred as linear_predict

OUT=ROOT/"results_v27/uncertainty"
RATES=(1.,.42)


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def prior_rows(clock, mask):
    # Only retained impressions strictly before the first row of this item-age bucket.
    kept=np.flatnonzero(mask[clock.group])
    if not len(kept): raise ValueError("Empty masked history")
    pointers=np.searchsorted(kept,clock.bucket,side="left")-1
    nearest=kept[np.maximum(pointers,0)]
    same_item=(pointers>=0)&(nearest>=clock.begin)
    order=clock.idx
    prev=np.empty_like(order)
    prev[order]=order[nearest]
    valid=np.empty(len(order),dtype=bool)
    valid[order]=same_item
    lag=(clock.age-clock.age[prev])*86400
    valid&=(lag>0)&(lag<3600)&(clock.a[:,7]==clock.a[prev,7])
    return prev,valid,lag


def network_features(b,a,prev,valid,lag,base,base_z):
    orig=additions(a,prev,valid,correction(b,a,prev,valid,lag))[2]
    active=np.flatnonzero(orig<0.)
    old=prev[active]
    freq=np.repeat(np.add.reduceat(valid,b.starts)/b.sizes,b.sizes)
    change=np.log((a[active,0].astype(float)+.001)/(a[old,0]+.001))
    columns=[np.log1p(lag[active])/3.-1.5, 2*freq[active]-1,change,abs(change),
             np.log1p(a[active,15])/2.-1.5,np.log1p(a[old,15])/2.-1.5,valid[old],
             a[active,16]-.5,a[old,16]-.5,np.log1p(np.maximum(a[active,7],0))/3.-1.,
             a[active,11],a[active,14],base_z[active]/2.,-orig[active]]
    x=np.nan_to_num(np.clip(np.column_stack(columns),-4.,4.),nan=0.).astype("float32")
    return Source(b.d.group,b.d.item,b.d.rows,base+orig,active,~valid,x,orig[active],b.starts,b.sizes)


def ckpt(day):
    target=ROOT/f"results_v22/neural/through_day{day-2}.pt"
    pack=torch.load(target,map_location="cpu",weights_only=True)
    if pack["recipe"]!=HASH or pack["last_fit_day"]!=day-2: raise ValueError("Checkpoint recipe or date mismatch")
    model=Strength(pack["width"])
    model.load_state_dict(pack["weights"])
    return model.eval(),sha(target)


def dated(day,archived,clusters,thinned):
    b=Boundary(day,labels=True)
    # Compute the linear feature contribution once. It contains no same-day repeat flags.
    v,linear_x,names=make(b)
    path=ROOT/f"results_v24/transport/day{day}.json"
    betas=json.loads(path.read_text())["tilted"]
    if list(betas)!=["gap",*names]: raise ValueError("Wrong chronological V24 coefficients")
    coef=np.asarray(list(betas.values()))
    residual=linear_predict(np.zeros_like(v),linear_x,coef)
    del linear_x
    gc.collect()
    a=array(b)
    clock=Clock(b,a)
    base=b.predict(.25)[0]
    zbase=standardize_by_query(b.d.group,base)
    offer=components(a,array(b,"offer_shape","v2/cache"))
    bulk=offer["bulk"]; revisit=offer["revisit"]
    del offer
    model,model_sha=ckpt(day)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    eligible=m.ideal>0
    def rank(scores):
        return m.per_query(scores)[eligible]
    q=archived.loc[archived.day==day].set_index("query_index").loc[m.group_ids[eligible]].reset_index()
    odds=np.load(ROOT/"results_v27/domain/train.npy",mmap_mode="r")[m.group_ids[eligible]]
    route=(q.pooled_odds.to_numpy()<1)
    np.testing.assert_array_equal(odds<1,route)
    np.testing.assert_allclose(odds,q.pooled_odds,rtol=2e-10,atol=2e-11)
    q["component"]=clusters.loc[m.group_ids[eligible]].component.to_numpy()
    np.testing.assert_array_equal(clusters.loc[m.group_ids[eligible]].day,day)
    np.testing.assert_allclose(q.v15,rank(base),rtol=0,atol=2e-15)
    true_row_path=ROOT/f"results_v22/neural/pred_day{day}.npy"
    total=[];extra=[]
    for rate in RATES:
        estimates=[]
        n=SPEC["seeds"] if rate<1 else 1
        for rep in range(n):
            seed=SPEC["seed"]+day*113+rep
            mask=np.random.default_rng(seed).random(len(b.starts))<rate
            prev,valid,lag=prior_rows(clock,mask)
            # Independently derived predecessors must agree with the historical audit's features.
            established,official=clock.features(mask)
            np.testing.assert_array_equal(valid,official)
            d=network_features(b,a,prev,valid,lag,base,zbase)
            np.testing.assert_array_equal(base+established["selective"],d.v21)
            del established
            neural,_=neural_predict(d,model)
            v22=d.v21+bulk+revisit
            if rate==1.:
                np.testing.assert_array_equal(neural,np.load(true_row_path,mmap_mode="r"))
                np.testing.assert_array_equal(v22,v)
            v25=rank(neural+bulk+revisit)
            v24=rank(v22+residual)
            v27=np.where(route,v24,v25)
            v22ndcg=rank(v22)
            if rate==1.:
                for proof,raw in ((v24,q.tilted),(v25,q.v25),(v27,q.domain)):
                    np.testing.assert_allclose(proof,raw,rtol=0,atol=2e-15)
            estimates.append(np.column_stack((v22ndcg,v24,v25,v27)))
            extra.append(dict(day=day,rate=rate,rep=rep,seed=seed,retained_queries=int(mask.sum()),total_queries=len(mask),
                              repeat_share=float(valid.mean()),active_negative_rows=len(d.active),
                              delta_vs_v25=float((v27-v25).mean()),delta_vs_v15=float((v27-q.v15).mean())))
        arr=np.mean(estimates,axis=0)
        check=thinned.loc[(thinned.day==day)&(thinned.rate==rate)].set_index("query_index").loc[q.query_index]
        np.testing.assert_allclose(check.candidate,arr[:,0],rtol=0,atol=2e-15)
        source=q[["day","query_index","fold","pooled_odds","v15","component"]].copy()
        source["routed24"]=route;source["retention"]=rate
        source[["v22","v24","v25","v27"]]=arr
        total.append(source)
        print(day,rate,"verified",n,"masks",float((source.v27-source.v25).mean()),float((source.v27-source.v15).mean()),flush=True)
    return pd.concat(total,ignore_index=True),extra,dict(v24_sha256=sha(path),v25_checkpoint_sha256=model_sha,last_training_day=day-2)


def ci(delta,w,groups):
    n=len(delta);mu=float(np.average(delta,weights=w))
    code=pd.factorize(groups,sort=False)[0]
    count=int(code.max())+1
    sums=np.bincount(code,weights=w*(delta-mu),minlength=count)
    se=float(np.sqrt((count/(count-1))*np.square(sums).sum())/w.sum())
    radius=float(student_t.ppf(.975,count-1))*se
    return dict(n=n,clusters=count,mean=mu,ci95=[mu-radius,mu+radius])


def summary(q):
    g=pd.MultiIndex.from_frame(q[["day","component"]])
    w=np.clip(q.pooled_odds.to_numpy(),.2,5.)
    data=dict(eligible=len(q),routed24=int(q.routed24.sum()),ndcg={name:float(q[name].mean()) for name in ("v22","v24","v25","v27","v15")})
    for other in ("v25","v15","v24"):
        delta=q.v27.to_numpy()-q[other].to_numpy()
        data["vs_"+other]=dict(raw=ci(delta,np.ones(len(q)),g),v11_weighted=ci(delta,w,g))
    return data


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    q=pd.read_csv(ROOT/"results_v27/gate/per_query.csv.gz",float_precision="round_trip",
                  usecols=["day","query_index","fold","pooled_odds","v15","v25","tilted","domain"])
    c=pd.read_csv(ROOT/"results_v21/audit/clusters.csv.gz",usecols=["day","query_index","component"]).set_index("query_index")
    thinned=pd.read_csv(ROOT/"results_v22/validation/per_query.csv.gz",float_precision="round_trip",usecols=["day","query_index","rate","candidate"])
    frames=[];extras=[];proof={}
    for day in (3,4):
        data,stat,h=dated(day,q,c,thinned)
        frames.append(data);extras+=stat;proof[day]=h
        gc.collect()
    allq=pd.concat(frames,ignore_index=True)
    allq.to_csv(OUT/"per_query.csv.gz",index=False,float_format="%.17g")
    df=pd.DataFrame(extras);df.to_csv(OUT/"replicas.csv",index=False,float_format="%.17g")
    report={}
    for rate,f in allq.groupby("retention"):
        sub={"late":f,**{f"day{day}":part for day,part in f.groupby("day")},"routed24_only":f[f.routed24],"routed25_only":f[~f.routed24]}
        report[str(rate)]={key:summary(part) for key,part in sub.items()}
    meta=dict(seeds=SPEC["seed"],replicates_at_42=SPEC["seeds"],sensitivity="Mask only prior exposure searches. Retain all target queries and their within-list features and fixed V11 routing.",
              inference="Paired per-query NDCGs averaged across replicas before inference. Clusters are connected components of unthinned repeat links within date. t interval with G-1 degrees of freedom. V11 weighting clips archived pooled density ratios to [0.2,5].",
              memory_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
              validations=["All full-history probabilities of routing imply identical route to saved V27. Every complete-history V24, V25, V27 per-query NDCG agrees with the release.",
                           "Neural full-history row scores bit-reproduce saved predictions. Masked V22 per-query mean exactly matches historical thinning up to roundoff.",
                           "Preserved embargo: D3 checkpoint trained through D1; D4 through D2."],
              checks=proof,report=report)
    (OUT/"report.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    for rate,day in report.items():
        print(rate,"late",day["late"],flush=True)


if __name__=="__main__":
    main()
