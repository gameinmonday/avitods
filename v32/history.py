"""Conditional listing history, strictly previous dates. Fit the score correction with a 24h label embargo."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, paired_delta
from v9.history_shift import keys
from v28.common import restore,Boundary,array
from v30.fresh import signals
from v19.bench import write

OUT=ROOT/"results_v32/history"
NAMES=["context_reversion","query_affinity","context_stable_reversion","context_day_momentum",
       "price_to_budget","price_to_budget_seen","confirmed_price_move","location_changed"]
SPEC=dict(primary="conditional_history",control="budget_only",features=NAMES,
    state="Exact listing, normalized query whitespace and case. Only strictly prior dates are published to the archive. Score by the relative pCTR rank of previous impressions; current pCTR and historic list ranks use only available impression features. No target enters the feature state.",
    schedule="Predict D0–D2 at V30 for the learned branch. D3 fits only D0,D1; D4 fits only D0,D1,D2. Production fits D0–4; input can include observations from already completed test dates. First test day 8 follows last training day 4.",
    linear_temperature=.8,prior_l2=45.,shrink_fit=.35,score_cap=.15,
    control_formula="0.18*change in proximity to buyer's historical median budget, plus .30 x this term if the exact listing was viewed previously. Log price moves outside [1/2,2] and conflicting historical prices do not enter.",
    evidence="current minus archived changes are measured using only prior dates. Compare D3,D4, their pooled V11-weighted and unweighted differences vs V30. Require D3,D4 and weighted late above zero; report uncertainty irrespective of pass.")


def load(p):
    return np.load(ROOT/p,mmap_mode="r",allow_pickle=False)


def query_codes():
    parts=[]
    for part in ("train","test"):
        g=load(f"cache/g_{part}.npy")
        starts=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
        offset=0;q=[]
        for chunk in pd.read_csv(ROOT/f"data/{part}.csv.gz",usecols=["query"],dtype=str,keep_default_na=False,chunksize=100000):
            lo,hi=np.searchsorted(starts,[offset,offset+len(chunk)])
            selected=chunk.iloc[starts[lo:hi]-offset,0]
            q.extend(selected.str.casefold().str.replace(r"\s+"," ",regex=True).str.strip().tolist())
            offset+=len(chunk)
        if len(q)!=len(starts) or len(g)!=offset: raise ValueError("Query IDs misaligned")
        parts.append((q,np.diff(np.r_[starts,len(g)])))
    names=pd.Index(sorted(set(parts[0][0]+parts[1][0])|{""}))
    return np.concatenate([np.repeat(names.get_indexer(q),sizes) for q,sizes in parts])


def archive():
    OUT.mkdir(parents=True,exist_ok=True)
    common_hash=np.r_[keys("train"),keys("test")]
    item=pd.factorize(common_hash,sort=False)[0].astype(np.int32)
    del common_hash
    qcode=query_codes()
    packed=(item.astype(np.uint64)<<32)|qcode.astype(np.uint64)
    pair=pd.factorize(packed,sort=False)[0].astype(np.int32)
    del packed
    days=np.r_[load("cache/day_train.npy"),load("cache/day_test.npy")]
    a1=load("cache/X_train.npy");a2=load("cache/X_test.npy");ntrain=len(a1)
    cut=days[ntrain-1]
    if max(days[:ntrain])>=min(days[ntrain:]): raise ValueError("Train/test dates overlap")
    # Integer encodings above only route dictionary lookups; no raw per-listing statistics were fit on future days.
    ni=int(item.max())+1; npair=int(pair.max())+1
    cnt_i=np.zeros(ni,np.int32);sum_i=np.zeros(ni);ld_i=np.full(ni,-100,np.int16)
    price_i=np.full(ni,np.nan);loc_i=np.full(ni,np.nan)
    cnt_p=np.zeros(npair,np.int32);sum_p=np.zeros(npair);sq_p=np.zeros(npair)
    nlast=np.zeros(npair,np.int32);last_mean=np.zeros(npair);ld_p=np.full(npair,-100,np.int16)
    reports=[]
    for dv in np.unique(days):
        d=int(dv);raw=np.flatnonzero(days==d)
        istrain=raw[-1]<ntrain
        inside=raw if istrain else raw-ntrain
        a=(a1 if istrain else a2)[inside]
        it=item[raw];pa=pair[raw];known_query=qcode[raw]!=0
        # Original within-search percentile in [-1,1], independent of any labels.
        z=2*a[:,16].astype(float)-1
        if not np.isfinite(z).all(): raise ValueError("Missing pCTR rank")
        nirow=cnt_i[it];n=cnt_p[pa];other=nirow-n
        rel=n/(n+2.)*known_query
        dt=d-ld_p[pa]
        decay=np.exp2(-(np.maximum(dt,1)-1)/4.)
        if np.any((n>0)&(dt<=0)) or np.any((nirow>0)&(ld_i[it]>=d)): raise ValueError("Unpublished date entered")
        mean=sum_p[pa]/np.maximum(n,1)
        omean=(sum_i[it]-sum_p[pa])/np.maximum(other,1)
        variance=np.maximum(0.,sq_p[pa]/np.maximum(n,1)-mean**2)
        reversion=(mean-z)*rel*decay
        affinity=(mean-omean)*rel*other/(other+2.)*decay
        stable=reversion*(n>=2)/(1.+4*np.sqrt(variance))
        older=n-nlast[pa]
        earlier=(sum_p[pa]-nlast[pa]*last_mean[pa])/np.maximum(older,1)
        momentum=(last_mean[pa]-earlier)*rel*older/(older+2.)*decay
        prior=price_i[it];current=a[:,1].astype(float);budget=a[:,13].astype(float)
        ratio=np.divide(current,prior,out=np.ones(len(it)),where=np.isfinite(prior)&(prior>0))
        usable=(nirow>0)&(current>0)&np.isfinite(current)&np.isfinite(prior)&(prior>0)&(ratio>=.5)&(ratio<=2)
        moved=usable&(np.abs(np.log(np.maximum(ratio,1e-9)))>np.log(1.02))
        price_decay=np.exp2(-(np.maximum(d-ld_i[it],1)-1)/5.)
        price=np.where(moved,-np.log(np.maximum(ratio,1e-9)),0.).clip(-.65,.65)*price_decay
        hasbudget=moved&np.isfinite(budget)&(budget>0)&(a[:,9]>0)
        proximity=np.zeros(len(it))
        proximity[hasbudget]=(np.abs(np.log(prior[hasbudget]/budget[hasbudget]))-np.abs(np.log(current[hasbudget]/budget[hasbudget]))).clip(-.65,.65)
        proximity*=price_decay
        seen=np.nan_to_num(a[:,8])>0
        loc=(nirow>0)&np.isfinite(loc_i[it])&np.isfinite(a[:,4])&(loc_i[it]!=a[:,4])
        x=np.column_stack([reversion,affinity,stable,momentum,proximity,proximity*seen,price,loc*price_decay]).astype(np.float32)
        if not np.isfinite(x).all(): raise ValueError("Nonfinite history features")
        np.save(OUT/f"features_day{d}.npy",x)
        counts=dict(zip(NAMES,(abs(x)>1e-10).sum(axis=0).tolist()))
        reports.append(dict(day=d,part="train" if istrain else "test",n=len(it),seen_item=int((nirow>0).sum()),
                            seen_query_item=int(((n>0)&known_query).sum()),seen_query_item_multiple_days=int(((older>0)&known_query).sum()),
                            nonzero=counts,nonzero_any=int((abs(x)>1e-10).any(axis=1).sum()),
                            max_prior_day=int(ld_i[it][nirow>0].max()) if np.any(nirow>0) else None))
        # Publish the complete date only after all its scores have been written.
        uni,inv=np.unique(it,return_inverse=True)
        nn=np.bincount(inv)
        cnt_i[uni]+=nn;sum_i[uni]+=np.bincount(inv,weights=z);ld_i[uni]=d
        for vals,table in [(current,price_i),(a[:,4],loc_i)]:
            lo=np.full(len(uni),np.inf);hi=np.full(len(uni),-np.inf)
            np.minimum.at(lo,inv,vals);np.maximum.at(hi,inv,vals)
            table[uni]=np.where(np.isfinite(lo)&(lo==hi),lo,np.nan)
        uni,inv=np.unique(pa,return_inverse=True)
        nn=np.bincount(inv);ss=np.bincount(inv,weights=z)
        cnt_p[uni]+=nn;sum_p[uni]+=ss;sq_p[uni]+=np.bincount(inv,weights=z*z)
        nlast[uni]=nn;last_mean[uni]=ss/nn;ld_p[uni]=d
        print("features",d,counts,flush=True)
    write(OUT/"coverage.json",reports)


def subset(b,base,x):
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    keep=(m.ideal>0)&np.logical_or.reduceat((x!=0.).any(axis=1),b.starts)
    take=np.repeat(keep,b.sizes)
    sizes=b.sizes[keep]
    target=b.d.y[take]/np.repeat(m.ideal[keep],sizes)
    return (np.array(x[take],dtype=np.float64),base[take],target,sizes)


def fit(chunks):
    chunks=[s for s in chunks if len(s[0])]
    if not chunks: return np.zeros(len(NAMES)),dict(queries=0,rows=0)
    x,z,y,sizes=[np.concatenate([c[i] for c in chunks]) for i in range(4)]
    start=np.r_[0,np.cumsum(sizes)[:-1]]
    gain=np.add.reduceat(y,start)
    T=SPEC["linear_temperature"]; reg=SPEC["prior_l2"]
    def objective(beta):
        logits=T*z+x@beta
        mx=np.maximum.reduceat(logits,start)
        exp=np.exp(logits-np.repeat(mx,sizes))
        den=np.add.reduceat(exp,start)
        val=np.dot(gain,np.log(den)+mx)-np.dot(y,logits)+.5*reg*np.dot(beta,beta)
        grad=x.T@(exp*np.repeat(gain/den,sizes)-y)+reg*beta
        return val,grad
    res=minimize(objective,np.zeros(len(NAMES)),jac=True,method="L-BFGS-B",options={"ftol":1e-13,"gtol":1e-6,"maxiter":100})
    if not res.success: raise RuntimeError(res.message)
    return res.x,dict(queries=len(sizes),rows=len(y),coefficients=dict(zip(NAMES,res.x.tolist())))


def predict(base,x,beta):
    correction=(SPEC["shrink_fit"]*(x@beta)/SPEC["linear_temperature"]).clip(-SPEC["score_cap"],SPEC["score_cap"])
    budget=.18*(x[:,4].astype(float)+.3*x[:,5])
    return dict(conditional_history=base+correction,budget_only=base+budget)


def candidate(b,base=None):
    """After a full fit, return selected test candidate scores in b's physical test row order."""
    if b.d.name!="test": raise ValueError("Production entry expects test")
    fit_file=OUT/"full.json"
    if not fit_file.exists(): raise ValueError("Run python -m v32.history evaluate before production inference")
    cols=read_json(fit_file)["coefficients"]
    beta=np.array([cols.get(k,0.) for k in NAMES])
    days=load("cache/day_test.npy")[b.d.rows]
    x=np.empty((len(days),len(NAMES)),np.float32)
    if not all((OUT/f"features_day{d}.npy").exists() for d in np.unique(days)): archive()
    for d in np.unique(days):
        mask=days==d
        x[mask]=np.load(OUT/f"features_day{d}.npy")
    if base is None: base=restore(b)[0]+signals(array(b))["fresh"]
    return predict(base,x,beta)


def read_json(path):
    return json.loads(path.read_text())


def summarize(p):
    result=dict(n=len(p),base=float(p.v30.mean()))
    weights=np.clip(p.odds.to_numpy(),.2,5.)
    for k in ("conditional_history","budget_only"):
        vals=p[k].to_numpy();diff=vals-p.v30.to_numpy()
        mu=float(np.average(diff,weights=weights))
        se=np.sqrt(len(p)/(len(p)-1)*np.square(weights*(diff-mu)).sum())/weights.sum()
        result[k]=dict(ndcg=float(vals.mean()),paired=paired_delta(vals,p.v30),weighted=dict(mean=mu,ci95=[mu-1.96*se,mu+1.96*se]),
                       winning_queries=int((diff>1e-14).sum()),losing_queries=int((diff< -1e-14).sum()),
                       changed_metric=int((abs(diff)>1e-14).sum()))
    return result


def evaluate():
    ref=pd.read_csv(ROOT/"results_v30/fresh/per_query.csv.gz",float_precision="round_trip",usecols=["day","query_index","pooled_odds","fresh","fold"])
    history=[];rows=[];active=[]
    for day in range(5):
        b=Boundary(day,labels=True)
        v=restore(b)[0]+signals(array(b))["fresh"]
        x=np.load(OUT/f"features_day{day}.npy")
        if len(x)!=len(b.d.rows): raise ValueError("Feature misalignment")
        beta,fitinfo=fit(history[:max(0,day-1)])
        candidates=predict(v,x,beta)
        write(OUT/f"model_day{day}.json",fitinfo)
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        ok=m.ideal>0
        sub=ref[ref.day==day].set_index("query_index").loc[m.group_ids[ok]].reset_index().rename(columns={"pooled_odds":"odds","fresh":"v30"})
        np.testing.assert_allclose(m.per_query(v)[ok],sub.v30,rtol=0,atol=2e-15)
        for name,scores in candidates.items():
            sub[name]=m.per_query(scores)[ok]
            different=abs(scores-v)>1e-12
            active.append(dict(day=day,variant=name,rows=int(different.sum()),queries=int(np.logical_or.reduceat(different,b.starts).sum()),
                               eligible_queries=int(np.logical_or.reduceat(different,b.starts)[ok].sum())))
        rows.append(sub)
        history.append(subset(b,v,x))
        print("day",day,"fit",fitinfo,"deltas",{k:float((sub[k]-sub.v30).mean()) for k in candidates},flush=True)
        del b,v,x;gc.collect()
    _,full=fit(history)
    write(OUT/"full.json",full)
    p=pd.concat(rows,ignore_index=True)
    stats={name:summarize(part) for name,part in {"all":p,"late":p[p.day>=3],"forward":p[p.day>0],
            **{f"day{day}":part for day,part in p.groupby("day")}}.items()}
    folds={str(k):summarize(f) for k,f in p[p.day==3].groupby("fold")}
    passed={k:all(stats[t][k]["paired"]["mean"]>1e-14 for t in ("day3","day4","late")) and stats["late"][k]["weighted"]["mean"]>1e-14
            for k in candidates}
    write(OUT/"report.json", dict(summaries=stats,folds=folds,score_changes=active,passed=passed))
    p.to_csv(OUT/"per_query.csv.gz",index=False,float_format="%.17g")
    print("late",stats["late"],"passed",passed,flush=True)
    if any(passed.values()):
        b=Boundary("test",labels=False)
        results=candidate(b)
        for name,ok in passed.items():
            if ok: np.save(OUT/f"scores_{name}_test.npy",results[name])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["all","archive","evaluate"])
    opts=cli.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    design={**SPEC,"sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if (OUT/"choice.json").exists() and read_json(OUT/"choice.json")!=design: raise ValueError("Frozen recipe differs")
    write(OUT/"choice.json",design)
    if opts.stage in ("all","archive"): archive()
    if opts.stage in ("all","evaluate"): evaluate()
