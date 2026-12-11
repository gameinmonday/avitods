"""Fit an embargoed nonlinear strength multiplier for existing V21 repeat penalties."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, paired_delta, standardize_by_query
from v15.metric_boundary import Boundary
from v20.recent import previous, correction
from v21.fatigue import additions
from v19.bench import array

CFG_FILE=Path(__file__).with_name("neural_recipe.json")
CFG=json.loads(CFG_FILE.read_text())
HASH=hashlib.sha256(CFG_FILE.read_bytes()).hexdigest()
OUT=ROOT/"results_v22/neural"
torch.set_num_threads(1)


@dataclass
class Source:
    group: np.ndarray
    item: np.ndarray
    rows: np.ndarray
    v21: np.ndarray
    active: np.ndarray
    fresh: np.ndarray
    x: np.ndarray
    penalty: np.ndarray
    starts: np.ndarray
    sizes: np.ndarray


def read(day):
    env=Boundary(day,labels=False)
    base,_=env.predict(.25)
    a=array(env)
    prev,valid,elapsed=previous(env,a)
    penalty=correction(env,a,prev,valid,elapsed)
    original=additions(a,prev,valid,penalty)[2]
    v21=base+original
    active=np.flatnonzero(original<0.)
    old=prev[active]
    if not (valid[active].all() and (elapsed[active]>0).all() and (elapsed[active]<3600).all()):
        raise ValueError("Invalid same-day prior exposure")
    fraction=np.repeat(np.add.reduceat(valid,env.starts)/env.sizes,env.sizes)
    log_ratio=np.log((a[active,0].astype(float)+.001)/(a[old,0]+.001))
    columns=[np.log1p(elapsed[active])/3.-1.5, 2*fraction[active]-1,
             log_ratio, np.abs(log_ratio), np.log1p(a[active,15])/2.-1.5,
             np.log1p(a[old,15])/2.-1.5, valid[old],
             a[active,16]-.5, a[old,16]-.5, np.log1p(np.maximum(a[active,7],0))/3.-1.,
             a[active,11], a[active,14], standardize_by_query(env.d.group,base)[active]/2,
             -original[active]]
    x=np.nan_to_num(np.clip(np.column_stack(columns),-4.,4.),nan=0.).astype("float32")
    return Source(env.d.group,env.d.item,env.d.rows,v21,active,~valid,x,original[active],env.starts,env.sizes)


@dataclass
class Training:
    fresh_score: np.ndarray
    fresh_gain: np.ndarray
    fresh_group: np.ndarray
    all_score: np.ndarray
    all_gain: np.ndarray
    all_group: np.ndarray
    repeat_index: np.ndarray
    repeat_x: np.ndarray
    repeat_penalty: np.ndarray


def compress(d,y):
    metric=PreparedNDCG(d.group,d.item,y)
    g=np.repeat(np.arange(len(d.starts)),d.sizes)
    idcg=metric.ideal
    gain=np.divide(y,np.repeat(idcg,d.sizes),out=np.zeros(len(y)),where=idcg[g]>0)
    # Calibrate on within-fresh-item choice. Each group needs a fresh action
    # and at least two fresh candidates for an informative likelihood term.
    nf=np.bincount(g,weights=d.fresh,minlength=len(idcg))
    yf=np.bincount(g,weights=y*d.fresh,minlength=len(idcg))
    cal=d.fresh & (nf[g]>=2) & (yf[g]>0)
    _,calg=np.unique(g[cal],return_inverse=True)
    mask=np.zeros(len(y),bool)
    mask[d.active]=True
    nr=np.bincount(g,weights=mask,minlength=len(idcg))
    chosen=(idcg>0)&(nr>0)&(nr<d.sizes)&(nf>0)
    take=chosen[g]
    rep=chosen[g[d.active]]
    ix=np.flatnonzero(take)
    _,ag=np.unique(g[ix],return_inverse=True)
    return Training(d.v21[cal],gain[cal],calg,d.v21[ix],gain[ix],ag,
                    np.flatnonzero(mask[ix]),d.x[rep],d.penalty[rep])


def concat(chunks):
    def join(name):
        return np.concatenate([getattr(d,name) for d in chunks])
    def shifted(name,shifts):
        offsets=np.r_[0,np.cumsum(shifts)[:-1]]
        return np.concatenate([getattr(d,name)+off for d,off in zip(chunks,offsets)])
    return Training(join("fresh_score"),join("fresh_gain"),
                    shifted("fresh_group",[len(np.unique(d.fresh_group)) for d in chunks]),
                    join("all_score"),join("all_gain"),
                    shifted("all_group",[len(np.unique(d.all_group)) for d in chunks]),
                    shifted("repeat_index",[len(d.all_group) for d in chunks]),
                    join("repeat_x"),join("repeat_penalty"))


class Strength(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(width,CFG["hidden_units"]),nn.Tanh(),nn.Linear(CFG["hidden_units"],1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,x):
        return CFG["train_bound"]*torch.tanh(self.net(x).flatten())


def expand(starts,sizes):
    return np.repeat(starts-(np.cumsum(sizes)-sizes),sizes)+np.arange(sizes.sum())


def fit(chunks):
    t=concat(chunks)
    fs,fg,fy=t.fresh_score,t.fresh_group,t.fresh_gain
    target_mass=np.bincount(fg,weights=fy)
    def objective(slope):
        logits=slope*np.clip(fs,-20,20)
        normalizer=np.log(np.bincount(fg,weights=np.exp(logits)))
        return (target_mass@normalizer - fy@logits)/target_mass.sum()
    T=float(minimize_scalar(objective,bounds=(.25,1.5),method="bounded").x)
    n=int(t.all_group[-1])+1
    idx=t.repeat_index
    q=t.all_group[idx]
    sizes=np.bincount(q,minlength=n)
    starts=np.cumsum(sizes)-sizes
    if not np.all(sizes>0): raise ValueError("Missing selected repeats")
    other=np.ones(len(t.all_score),bool)
    other[idx]=False
    score=np.clip(t.all_score,-20,20)*T
    fixed=np.log(np.bincount(t.all_group[other],weights=np.exp(score[other]),minlength=n))
    if not np.isfinite(fixed).all(): raise ValueError("Missing unpenalized alternatives")
    total_gain=np.bincount(t.all_group,weights=t.all_gain)
    repeat_target=np.bincount(q,weights=t.all_gain[idx],minlength=n)
    values=[t.repeat_x,score[idx],t.repeat_penalty*T,t.all_gain[idx],fixed,total_gain,repeat_target]
    x,base,penalty,gain,others,total,rep=[torch.from_numpy(a.astype("float32",copy=False)) for a in values]
    torch.manual_seed(CFG["seed"])
    model=Strength(x.shape[1])
    opt=torch.optim.AdamW(model.parameters(),lr=CFG["lr"],weight_decay=CFG["adamw"])
    rng=np.random.default_rng(CFG["seed"])
    batch=CFG["batch_queries"]
    for _ in range(CFG["epochs"]):
        sequence=rng.permutation(n)
        for lo in range(0,n,batch):
            qr=sequence[lo:lo+batch]
            lens=sizes[qr]
            rows=expand(starts[qr],lens)
            group=torch.from_numpy(np.repeat(np.arange(len(qr)),lens))
            delta=model(x[rows])
            logit=base[rows]+delta*penalty[rows]
            logsum=torch.zeros(len(qr)).index_add_(0,group,torch.exp(logit)).log()
            odds=logsum-others[qr]
            binary=rep[qr]*F.softplus(-odds)+(total[qr]-rep[qr])*F.softplus(odds)
            inside=gain[rows]*(logsum[group]-logit)
            regularizer=torch.zeros(len(qr)).index_add_(0,group,delta.square())/torch.from_numpy(lens)
            loss=(binary.mean()+CFG["within_repeat_weight"]*inside.sum()/len(qr)
                  +CFG["multiplier_l2"]*regularizer.mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval(),{"temperature":T,"fresh_queries":len(target_mass),"mixed_queries":n,"repeated_rows":len(q)}


def predict(d,model):
    pred=d.v21.copy()
    if model is None: return pred,{}
    with torch.inference_mode():
        delta=np.concatenate([model(torch.from_numpy(d.x[i:i+4096])).numpy() for i in range(0,len(d.x),4096)])
    multiplier=1+CFG["deployment_shrinkage"]*delta
    pred[d.active]+=d.penalty*(multiplier-1)
    if not np.isfinite(pred).all(): raise ValueError("Invalid scores")
    stats=np.quantile(multiplier,[0,.1,.5,.9,1])
    return pred,{"active_rows":len(delta),"strength_quantiles":[float(v) for v in stats]}


def summary(f):
    diff=f.candidate-f.v21
    return {"n":len(f),"candidate":float(f.candidate.mean()),"v21":float(f.v21.mean()),
            "delta":paired_delta(f.candidate,f.v21),"wins":int((diff>1e-14).sum()),
            "losses":int((diff < -1e-14).sum())}


def weighted(f,limits):
    w=np.clip(f.pooled_odds.to_numpy(),*limits)
    d=(f.candidate-f.v21).to_numpy()
    a=np.average(d,weights=w)
    se=np.sqrt(len(w)/(len(w)-1)*np.square(w*(d-a)).sum())/w.sum()
    return {"delta":float(a),"ci95":[float(a-1.96*se),float(a+1.96*se)],
            "eligible":len(f),"ess":float(w.sum()**2/np.square(w).sum())}


def ckpt(day):
    return OUT/("production.pt" if day==4 else f"through_day{day}.pt")


def write_model(model,last,meta):
    torch.save({"weights":model.state_dict(),"width":len(CFG["features"]),
                "recipe":HASH,"last_fit_day":last,"fit":meta},ckpt(last))


def test(path):
    pack=torch.load(path,map_location="cpu",weights_only=True)
    if pack["recipe"]!=HASH: raise ValueError("Recipe hash mismatch")
    model=Strength(pack["width"])
    model.load_state_dict(pack["weights"])
    d=read("test")
    reference=np.load(ROOT/"results_v21/fatigue/selective/scores.npy",mmap_mode="r")
    np.testing.assert_array_equal(d.v21,reference)
    pred,stats=predict(d,model.eval())
    dest=OUT/"pred_test.npy"
    np.save(dest,pred)
    report={**stats,"rows":len(pred),"searches":len(d.starts),"scores_sha256":hashlib.sha256(dest.read_bytes()).hexdigest()}
    print(json.dumps(report),flush=True)
    return report


def run(production):
    began=time.monotonic()
    OUT.mkdir(exist_ok=True,parents=True)
    ref=pd.read_csv(ROOT/"results_v21/fatigue/per_query.csv.gz",
                    usecols=["query_index","day","selective","pooled_odds","fold","n_contacts"],float_precision="round_trip")
    pieces,frames,details=[],[],{}
    for day in range(5):
        d=read(day)
        permitted=pieces[:max(day-1,0)]
        if permitted:
            model,stat=fit(permitted)
            write_model(model,day-2,stat)
        else:
            model,stat=None,{}
        pred,adjustment=predict(d,model)
        np.save(OUT/f"pred_day{day}.npy",pred)
        # Evaluation targets are obtained after the score is fixed.
        y=np.load(ROOT/"cache/y_train.npy",mmap_mode="r")[d.rows]
        metric=PreparedNDCG(d.group,d.item,y)
        good=metric.ideal>0
        frame=ref[ref.day==day].set_index("query_index").loc[metric.group_ids[good]].reset_index()
        frame=frame.rename(columns={"selective":"v21"})
        np.testing.assert_allclose(metric.per_query(d.v21)[good],frame.v21,rtol=0,atol=2e-15)
        frame["candidate"]=metric.per_query(pred)[good]
        frames.append(frame)
        details[str(day)]={**summary(frame),"permitted_days":list(range(len(permitted))),
                           "temperature_fit":stat,"adjustment":adjustment}
        print(json.dumps({str(day):details[str(day)]}),flush=True)
        if day<3 or production: pieces.append(compress(d,y))
    q=pd.concat(frames,ignore_index=True)
    q.to_csv(OUT/"per_query.csv.gz",index=False,float_format="%.17g")
    windows={"all":q,"learned_days":q[q.day>=2],"late":q[q.day>=3],"contacts":q[q.n_contacts>0]}
    clips=json.loads((ROOT/"results_v11/shift/report.json").read_text())["method"]["clips"]
    result={"choice_sha256":HASH,"parameters":sum(p.numel() for p in model.parameters()),"days":details,
            "windows":{k:summary(f) for k,f in windows.items()},
            "day3_folds":{str(k):summary(f) for k,f in q[q.day==3].groupby("fold")},
            "shift":{k:{name:weighted(f,lim) for name,lim in clips.items()} for k,f in windows.items()},
            "evaluation_seconds":time.monotonic()-began}
    if production:
        prod,info=fit(pieces)
        write_model(prod,4,info)
        result["production"]={**test(ckpt(4)),**info}
    (OUT/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["evaluate","all","predict-test"])
    cli.add_argument("--model",type=Path,default=ckpt(4))
    a=cli.parse_args()
    if a.stage=="predict-test": test(a.model)
    else: run(production=a.stage=="all")
