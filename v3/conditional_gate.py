"""Fit four query-dependent interactions on top of the published v2 mixture."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0,str(Path(__file__).resolve().parent))
import common as c

OUT=c.V3/"conditional"
L2=.05
DESCRIPTORS=["log_query_size","log_pctr_sd","history_present_share","mean_log_query_words"]


def descriptors(rows, starts, sizes):
    raw=rows.features("X",["pctr_group_std","user_history_present"])
    words=rows.features("text",["txt_query_words"])[:,0]
    sd=np.log(np.maximum(np.nan_to_num(raw[starts,0]),0)+1e-3)
    present=np.add.reduceat(np.nan_to_num(raw[:,1]),starts)/sizes
    length=np.add.reduceat(np.log1p(np.maximum(np.nan_to_num(words),0)),starts)/sizes
    return np.column_stack([np.log1p(sizes),sd,present,length])


def weights(q, prior, b):
    logits=np.log(prior) + q @ b
    exps=np.exp(logits-np.max(logits,axis=1,keepdims=True))
    return exps/exps.sum(axis=1,keepdims=True)


def fit(q, scores, sizes, gains, prior):
    starts=np.r_[0,sizes.cumsum()[:-1]]
    mass=np.add.reduceat(gains,starts)
    row_mass=np.repeat(mass,sizes)
    center=q.mean(axis=0)
    scale=np.maximum(q.std(axis=0),1e-6)
    design=np.clip((q-center)/scale,-3,3)
    dim=(design.shape[1],scores.shape[1])
    def objective(flat):
        b=flat.reshape(dim)
        w=weights(design,prior,b)
        pred=np.einsum("ij,ij->i",scores,np.repeat(w,sizes,axis=0))
        pred-=np.repeat(np.maximum.reduceat(pred,starts),sizes)
        exps=np.exp(pred)
        denom=np.add.reduceat(exps,starts)
        likelihood=(np.einsum("i,i->",mass,np.log(denom))-np.einsum("i,i->",gains,pred))/len(sizes)
        residual=(exps/np.repeat(denom,sizes)*row_mass-gains)/len(sizes)
        dw=np.add.reduceat(scores*residual[:,None],starts,axis=0)
        dq=w*(dw-(dw*w).sum(axis=1,keepdims=True))
        grad=design.T @ dq + L2*b
        return float(likelihood+.5*L2*np.sum(b*b)),grad.ravel()
    result=minimize(objective,np.zeros(np.prod(dim)),jac=True,method="L-BFGS-B",
                    options={"ftol":1e-12,"gtol":1e-7,"maxiter":120})
    if not result.success: raise RuntimeError(result.message)
    return {"center":center.tolist(),"scale":scale.tolist(),"b":result.x.reshape(dim).tolist(),
            "loss":float(result.fun),"iterations":int(result.nit)}


def predict(data,q,sizes,params):
    names=list(params["prior"])
    prior=np.array(list(params["prior"].values()))
    design=np.clip((q-np.array(params["center"]))/np.array(params["scale"]),-3,3)
    w=weights(design,prior,np.array(params["b"]))
    result=np.zeros(sum(sizes),dtype=np.float64)
    for j,name in enumerate(names):
        result+=np.repeat(w[:,j],sizes)*data[name]
    return result


def main():
    OUT.mkdir(exist_ok=True)
    choice=c.frozen()
    folds={m["fold"]:m["weights"] for m in choice["stack"]["folds"]}
    prior_full=choice["weights"]
    names=set(prior_full).union(*folds.values())
    rows=c.Rows("d3")
    metric,eligible,fold=c.d3_metric(rows)
    data=c.v2_columns(rows,names)
    q=descriptors(rows,metric.starts,metric.sizes)
    holdout_labels=np.full(len(q),-1)
    holdout_labels[eligible]=fold
    all_params={}
    for j in [*range(c.FOLDS),None]:
        train=eligible & (holdout_labels!=j) if j is not None else eligible
        prior=folds[j] if j is not None else prior_full
        names=list(prior)
        selected_rows=np.repeat(train,metric.sizes)
        sizes=metric.sizes[train]
        gains=metric.y[selected_rows]/np.repeat(metric.ideal[train],sizes)
        scores=np.column_stack([data[name][selected_rows] for name in names])
        params=fit(q[train],scores,sizes,gains,np.array([prior[name] for name in names]))
        params["prior"]=prior
        all_params[str(j) if j is not None else "full"]=params
        if j is not None:
            c.save(OUT/f"pred_fold{j}.npy",predict(data,q,metric.sizes,params))
    for split in ("valid","test","early"):
        rows=c.Rows(split)
        starts=c.group_starts(rows.group)
        sizes=np.diff(np.r_[starts,len(rows.group)])
        data=c.v2_columns(rows,prior_full)
        q=descriptors(rows,starts,sizes)
        c.save(OUT/f"pred_{split}.npy",predict(data,q,sizes,all_params["full"]))
    c.ensemble.write_json(OUT/"params.json",{"l2":L2,"descriptors":DESCRIPTORS,"models":all_params})
    print("Conditional gate fitted on day-3 folds and all day 3; scoring complete.",flush=True)


if __name__=="__main__":
    main()
