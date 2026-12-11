"""Chronological V19 set-attention ranking with entropically relaxed positions."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, group_starts, paired_delta, standardize_by_query
from v10.tiny_contacts import probabilities
from v15.metric_boundary import Boundary

OUT=ROOT/"results_v19/neural"
SPEC_PATH=Path(__file__).with_name("neural_spec.json")
CFG=json.loads(SPEC_PATH.read_text())
SPEC_HASH=hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest()
K=CFG["k"]
DISC=torch.zeros(K)
DISC[:10]=1/torch.log2(torch.arange(2,12,dtype=torch.float32))
torch.set_num_threads(1)


@dataclass
class Slate:
    x: np.ndarray
    anchor: np.ndarray
    valid: np.ndarray
    changeable: np.ndarray
    rows: np.ndarray
    source_rows: np.ndarray
    baseline: np.ndarray
    item: np.ndarray
    group: np.ndarray


def read_slates(day):
    env=Boundary(day,labels=False)
    split=env.d
    baseline,exchanged=env.predict(.25)
    source="test" if day=="test" else "train"
    starts,sizes=env.starts,env.sizes
    order=np.lexsort((split.item,-baseline,split.group))
    vis=np.arange(K)[None,:] < sizes[:,None]
    index=order[np.minimum(starts[:,None]+np.arange(K), (starts+sizes-1)[:,None])]
    scores=baseline[index]
    tied_inside=np.any(vis[:,1:] & (scores[:,:-1]==scores[:,1:]),axis=1)
    first_after=order[np.minimum(starts+K,starts+sizes-1)]
    tied_boundary=(sizes>K)&(baseline[first_after]==scores[:,-1])
    changeable=(sizes>1)&(~exchanged)&(~tied_inside)&(~tied_boundary)

    tab=np.load(ROOT/f"cache/X_{source}.npy",mmap_mode="r")
    tab_names=json.loads((ROOT/"cache/names.json").read_text())
    def column(name):
        return np.nan_to_num(tab[split.rows,tab_names.index(name)],nan=0.,posinf=0.,neginf=0.)
    prob=probabilities(split)
    phrase=np.load(ROOT/f"results_v9/text/phrase_{source}.npy",mmap_mode="r")[split.rows]
    z=lambda val: standardize_by_query(split.group,val)
    pctr=column("pctr")
    zv=z(baseline)
    delta=split.z-zv[:,None]
    inputs=[delta[index],scores[:,:,None]]
    extra=[
        z(np.sqrt(np.maximum(pctr,0)))[index], pctr[index],
        z(np.log(np.maximum(prob[:,1]+prob[:,2],1e-8)))[index],
        z(np.log(np.maximum(prob[:,2],1e-8)))[index],
        phrase[index], (env.v12-env.blend99)[index]*5,
        split.z[index].std(axis=2), np.broadcast_to(np.linspace(0,1,K),scores.shape),
        column("price_pct")[index]-.5, column("item_age_days_pct")[index]-.5,
        np.log1p(np.maximum(column("user_item_views_7d"),0))[index],
        column("price_vs_user_logcat_median_7d")[index],
        column("user_logcat_view_share_7d")[index]
    ]
    inputs.extend(v[:,:,None] for v in extra)
    x=np.ascontiguousarray(np.clip(np.concatenate(inputs,axis=2),-5,5),dtype="float32")
    x[~vis]=0
    return Slate(x,scores.astype("float32"),vis,changeable,index,split.rows,baseline,split.item,split.group)


class SetRank(nn.Module):
    def __init__(self,width):
        super().__init__()
        h=CFG["hidden"]
        a=CFG["attention_width"]
        self.encode=nn.Sequential(nn.Linear(width,h),nn.LayerNorm(h),nn.SiLU())
        self.keys=nn.Linear(h,a,bias=False)
        self.queries=nn.Linear(h,a,bias=False)
        self.values=nn.Linear(h,a,bias=False)
        self.decode=nn.Sequential(nn.Linear(h+a,h),nn.SiLU(),nn.Dropout(CFG["dropout"]),nn.Linear(h,1))
        self.skip=nn.Linear(width,1,bias=False)
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)
        nn.init.zeros_(self.skip.weight)

    def forward(self,x,anchor,valid):
        h=self.encode(x)
        affinity=torch.bmm(self.queries(h),self.keys(h).transpose(1,2))/CFG["attention_width"]**.5
        distance=(anchor[:,:,None]-anchor[:,None,:]).abs()/CFG["neighbor_scale"]
        logits=(affinity-distance).masked_fill(~valid[:,None,:],-1e4)
        context=torch.bmm(torch.softmax(logits,dim=2),self.values(h))
        residual=self.skip(x)+self.decode(torch.cat((h,context),dim=2))
        return CFG["train_correction_bound"]*torch.tanh(residual.squeeze(2))*valid


def assignment(scores,slots,vis):
    cost=(scores[:,:,None]-slots[:,None,:]).abs()/CFG["sinkhorn_temperature"]
    kernel=torch.exp(-cost.clamp(max=30))*(vis[:,:,None]&vis[:,None,:])
    # Each padded item is permanently assigned to its own dummy slot.
    kernel=kernel+torch.diag_embed((~vis).float())
    for _ in range(CFG["sinkhorn_rounds"]):
        kernel=kernel/kernel.sum(dim=2,keepdim=True).clamp_min(1e-12)
        kernel=kernel/kernel.sum(dim=1,keepdim=True).clamp_min(1e-12)
    return kernel


def labeled(slates,y):
    metric=PreparedNDCG(slates.group,slates.item,y)
    use=slates.changeable & (metric.ideal>0)
    if not use.any(): raise ValueError("No eligible train lists")
    gains=y[slates.rows[use]] / metric.ideal[use,None]
    gains[~slates.valid[use]]=0
    return (slates.x[use],slates.anchor[use],slates.valid[use],gains.astype("float32"))


def fit(chunks):
    x,anchor,vis,gains=[torch.from_numpy(np.concatenate(col)) for col in zip(*chunks)]
    torch.manual_seed(CFG["seed"])
    model=SetRank(x.shape[-1])
    opt=torch.optim.AdamW(model.parameters(),lr=CFG["lr"],weight_decay=CFG["weight_decay"])
    rng=np.random.default_rng(CFG["seed"])
    for _ in range(CFG["epochs"]):
        perm=rng.permutation(len(x))
        for lo in range(0,len(x),CFG["batch_size_queries"]):
            batch=perm[lo:lo+CFG["batch_size_queries"]]
            s=anchor[batch]
            mask=vis[batch]
            corr=model(x[batch],s,mask)
            p=assignment(s+corr,s,mask)
            with torch.no_grad(): ref=assignment(s,s,mask)
            utility=(gains[batch]*torch.matmul(p,DISC)).sum(1)
            kl=(ref*(ref.clamp_min(1e-12).log()-p.clamp_min(1e-12).log())).sum((1,2))/mask.sum(1)
            loss=(-utility+CFG["kl_strength"]*kl+CFG["square_strength"]*corr.square().sum(1)/mask.sum(1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
    model.eval()
    # Candidate encoder and attention output should permute with all its inputs.
    with torch.inference_mode():
        n=min(24,len(x))
        perm=torch.arange(K-1,-1,-1)
        initial=model(x[:n],anchor[:n],vis[:n])
        reverse=model(x[:n,perm],anchor[:n,perm],vis[:n,perm])
        torch.testing.assert_close(initial[:,perm],reverse,atol=2e-6,rtol=0.)
    return model


def forecast(slates,model):
    score=slates.baseline.copy()
    changes=np.zeros(len(slates.anchor),np.int16)
    changed_set=np.zeros(len(slates.anchor),bool)
    changed_top=np.zeros(len(slates.anchor),bool)
    if model is not None:
        which=np.flatnonzero(slates.changeable)
        with torch.inference_mode():
            for lo in range(0,len(which),512):
                q=which[lo:lo+512]
                idx=slates.rows[q]
                mask=slates.valid[q]
                corr=model(torch.from_numpy(slates.x[q]),torch.from_numpy(slates.anchor[q]),
                           torch.from_numpy(mask)).numpy()
                value=np.where(mask,slates.baseline[idx]+CFG["inference_shrinkage"]*corr,-np.inf)
                # Reuse the original score multiset. The lexical secondary key gives exact ties.
                ranking=np.lexsort((slates.item[idx],-value),axis=1)
                new=np.take_along_axis(idx,ranking,axis=1)
                score[new[mask]]=slates.baseline[idx[mask]]
                changes[q]=((ranking!=np.arange(K)) & mask).sum(1)
                changed_top[q]=ranking[:,0]!=0
                changed_set[q]=(ranking[:,:10]>=10).any(1)&(mask.sum(1)>10)
    if not np.isfinite(score).all(): raise ValueError("Invalid prediction")
    return score,changes,changed_set,changed_top


def report(rows):
    return {"eligible":len(rows),"candidate":float(rows.candidate.mean()),"v15":float(rows.v15.mean()),
            "delta":paired_delta(rows.candidate,rows.v15),"wins":int((rows.candidate>rows.v15+1e-14).sum()),
            "losses":int((rows.candidate<rows.v15-1e-14).sum())}


def shift(frame):
    idmap=pd.read_csv(ROOT/"results_all_days/per_query.csv.gz",usecols=["day","query_index","search_id"],dtype={"search_id":str})
    odds=pd.read_csv(ROOT/"results_v11/shift/oof_query_odds.csv.gz",usecols=["day","search_id","pooled_odds"],dtype={"search_id":str})
    rows=frame.merge(idmap,on=["day","query_index"],validate="one_to_one").merge(odds,on=["day","search_id"],validate="one_to_one")
    if len(rows)!=len(frame): raise ValueError("Missing query shift weight")
    clips=json.loads((ROOT/"results_v11/shift/report.json").read_text())["method"]["clips"]
    result={}
    for name,sub in (("all",rows),("forward",rows[rows.day>=1]),("days3_4",rows[rows.day>=3])):
        result[name]={}
        for key,bounds in clips.items():
            w=np.clip(sub.pooled_odds.to_numpy(),*bounds)
            diff=(sub.candidate-sub.v15).to_numpy()
            point=np.average(diff,weights=w)
            se=(np.square(w*(diff-point)).sum()*len(w)/(len(w)-1))**.5/w.sum()
            result[name][key]={"n":len(sub),"ess":float(w.sum()**2/np.square(w).sum()),"delta":float(point),
                               "ci95":[float(point-1.96*se),float(point+1.96*se)]}
    return result


def path(day):
    return OUT/(f"through_day{day}.pt" if day<4 else "production.pt")


def save_model(model,day,width):
    torch.save({"weights":model.state_dict(),"width":width,"recipe":SPEC_HASH,"last_fit_day":day},path(day))


def recover(file):
    doc=torch.load(file,map_location="cpu",weights_only=True)
    if doc["recipe"]!=SPEC_HASH: raise ValueError("Model uses a different recipe")
    model=SetRank(doc["width"])
    model.load_state_dict(doc["weights"])
    return model.eval()


def run(production):
    OUT.mkdir(exist_ok=True,parents=True)
    elapsed=time.monotonic()
    ref=pd.read_csv(ROOT/"results_v15/metric/per_query.csv.gz",usecols=["day","query_index","candidate"],float_precision="round_trip")
    chunks,frames=[],[]
    summary={}
    for day in range(5):
        d=read_slates(day)
        model=fit(chunks) if day>0 else None
        if model is not None: save_model(model,day-1,d.x.shape[-1])
        pred,count,sets,top=forecast(d,model)
        np.save(OUT/f"pred_day{day}.npy",pred)
        y=np.load(ROOT/"cache/y_train.npy",mmap_mode="r")[d.source_rows]
        metric=PreparedNDCG(d.group,d.item,y)
        good=metric.ideal>0
        frame=pd.DataFrame({"query_index":metric.group_ids[good],"day":day,"v15":metric.per_query(d.baseline)[good],
                            "candidate":metric.per_query(pred)[good]})
        expected=ref.loc[ref.day==day].set_index("query_index").loc[frame.query_index].candidate
        np.testing.assert_allclose(frame.v15,expected,rtol=0.,atol=2e-15)
        summary[str(day)]={**report(frame),"fit_days":list(range(day)),"all_queries_changed":int((count>0).sum()),
                           "all_top10_sets_changed":int(sets.sum()),"all_top1_changed":int(top.sum()),
                           "rows_scored":len(pred)}
        print(json.dumps({str(day):summary[str(day)]}),flush=True)
        frames.append(frame)
        if day<4 or production: chunks.append(labeled(d,y))
    rows=pd.concat(frames,ignore_index=True)
    rows.to_csv(OUT/"per_query.csv.gz",index=False,float_format="%.17g")
    doc={"recipe_sha256":SPEC_HASH,"parameters":sum(w.numel() for w in model.parameters()),
         "days":summary,"all":report(rows),"forward":report(rows[rows.day>0]),"days3_4":report(rows[rows.day>=3]),
         "shift":shift(rows),"fit_queries_by_day":[len(x[0]) for x in chunks],"elapsed_seconds":time.monotonic()-elapsed}
    if production:
        prod=fit(chunks)
        save_model(prod,4,d.x.shape[-1])
        test=predict_test(path(4))
        doc["production"]=test
    (OUT/"report.json").write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n")


def predict_test(file):
    m=recover(file)
    d=read_slates("test")
    expected=np.load(ROOT/"results_v15/metric/scores_test.npy",mmap_mode="r")
    np.testing.assert_array_equal(expected,d.baseline)
    pred,changes,sets,top=forecast(d,m)
    out=OUT/"pred_test.npy"
    np.save(out,pred)
    report={"rows":len(pred),"searches":len(d.anchor),"changes":int((changes>0).sum()),
            "top10_sets_changed":int(sets.sum()),"top1_changed":int(top.sum()),
            "pred_test_sha256":hashlib.sha256(out.read_bytes()).hexdigest()}
    print(json.dumps(report),flush=True)
    return report


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["evaluate","all","predict-test"])
    cli.add_argument("--model",type=Path,default=path(4))
    a=cli.parse_args()
    if a.stage=="predict-test": predict_test(a.model)
    else: run(production=a.stage=="all")
