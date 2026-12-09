"""Rescale stack components with a shrunken variance on a fixed top-K from the released 99/1 ranker."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, group_starts, paired_delta, standardize_by_query
from v8.data import BASE, load_split
from v9.fusion import tiny_scores, assess, aggregate

OUT=ROOT/"results_v12/scope_norm"
LEADER={"scope":"original"}
SCOPES=("tiny","both","hierarchy")
EPS=1e-14


def recipes():
    return [LEADER]+[dict(scope=s,k=k) for s in SCOPES for k in (10,16)]


class Features:
    def __init__(self, split, labels=False):
        self.d=d=load_split(split,labels=labels)
        self.starts=group_starts(d.group)
        self.sizes=np.diff(np.r_[self.starts,len(d.group)])
        self.v3=standardize_by_query(d.group,d.incumbent)
        self.tiny=standardize_by_query(d.group,tiny_scores(d))
        self.leader=.99*self.v3+.01*self.tiny
        order=np.lexsort((d.item,-self.leader,d.group))
        self.rank=np.empty(len(order),dtype=np.int32)
        self.rank[order]=np.arange(len(order))-np.repeat(self.starts,self.sizes)+1
        self.top={k:self.rank<=k for k in (10,16)}

    def scoped(self, z, k):
        # z is centered on the full search and has variance 1 or 0. Centering elsewhere adds
        # only a query-specific constant, which disappears either during sorting or at the next z.
        m=np.minimum(k,self.sizes)
        select=self.top[k]
        local_sum=np.add.reduceat(z*select,self.starts)
        local_sum_sq=np.add.reduceat(z*z*select,self.starts)
        variance=np.maximum(0.,local_sum_sq/m-(local_sum/m)**2)
        scale=np.maximum(.6,np.sqrt((m*variance+10.)/(m+10.)))
        scale[self.sizes<=k]=1.
        return z/np.repeat(scale,self.sizes)

    def predict(self,recipe):
        if recipe==LEADER:
            return self.leader
        d=self.d
        scope=recipe["scope"]
        k=recipe["k"]
        tiny=self.scoped(self.tiny,k)
        if scope=="tiny":
            base=self.v3
        elif scope=="both":
            base=self.scoped(self.v3,k)
        elif scope=="hierarchy":
            mid=np.zeros(len(d.group),dtype=np.float64)
            for name in sorted(BASE):
                j=BASE.index(name)
                mid+=d.v2_weights[d.config,j]*self.scoped(d.z[:,j],k)
            h=d.share[d.config]
            stem=self.scoped(standardize_by_query(d.group,mid),k)
            hard=self.scoped(d.z[:,-1],k)
            upper=(1-h)*stem+h*hard
            upper[h==0]=mid[h==0]
            upper[h==1]=d.raw[h==1,-1]
            base=self.scoped(standardize_by_query(d.group,upper),k)
        else:
            raise ValueError(scope)
        score=.99*base+.01*tiny
        full=self.sizes<=k
        rows=np.repeat(full,self.sizes)
        np.testing.assert_array_equal(score[rows],self.leader[rows])
        return score


def save(name,value):
    OUT.mkdir(exist_ok=True,parents=True)
    file=OUT/name
    temp=file.with_suffix(".tmp")
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    temp.replace(file)


def load(name):
    return json.loads((OUT/name).read_text())


def sha(name):
    return hashlib.sha256((OUT/name).read_bytes()).hexdigest()


def early():
    grid=recipes()
    result={str(d):assess(Features(d,labels=True),grid) for d in (0,1,2)}
    trials=[]
    for i,recipe in enumerate(grid):
        days={d:records[i] for d,records in result.items()}
        trials.append(dict(recipe=recipe,days=days,pooled=aggregate(list(days.values()))))
    winners={}
    for s in SCOPES:
        pool=[r for r in trials if r["recipe"]["scope"]==s and r["pooled"]["vs_fixed01"]["mean"]>EPS and r["pooled"]["positive_days"]>=2]
        winners[s]=max(pool,key=lambda r:r["pooled"]["vs_fixed01"]["mean"]) if pool else trials[0]
    save("early.json",dict(trials=trials,winners=winners))
    print("Early",[(k,r["recipe"],r["pooled"]["vs_fixed01"]["mean"]) for k,r in winners.items()],flush=True)


def confirm():
    winners=load("early.json")["winners"]
    records=assess(Features(3,labels=True),[winners[s]["recipe"] for s in SCOPES],include_folds=True)
    rows=dict(zip(SCOPES,records))
    for s,r in rows.items():
        r["early_delta"]=winners[s]["pooled"]["vs_fixed01"]["mean"]
        r["fold_wins"]=sum(fold["mean"]>EPS for fold in r["fold_delta"].values())
        r["passed"]=r["early_delta"]>EPS and r["vs_fixed01"]["mean"]>EPS and r["fold_wins"]>=3
    passing=[s for s,r in rows.items() if r["passed"]]
    selected=max(passing or SCOPES,key=lambda s:rows[s]["vs_fixed01"]["mean"] if passing else rows[s]["early_delta"])
    result=dict(selected_scope=selected,recipe=rows[selected]["recipe"],passed=bool(passing),day3=rows,
                early_sha256=sha("early.json"),rule="If no D3 pass, the largest early winner remains diagnostic only.")
    save("choice.json",result)
    print("D3",selected,result["passed"],[(s,r["recipe"],r["vs_fixed01"]["mean"],r["fold_wins"]) for s,r in rows.items()],flush=True)


def per_query(day,recipe):
    x=Features(day,labels=True)
    d=x.d
    m=PreparedNDCG(d.group,d.item,d.y)
    keep=m.ideal>0
    return pd.DataFrame(dict(day=day,query_index=m.group_ids[keep],size=m.sizes[keep],
                             scope_norm=m.per_query(x.predict(recipe))[keep],fixed01=m.per_query(x.leader)[keep],
                             v3=m.per_query(d.incumbent)[keep]))


def weighted(p,odds):
    w=np.clip(p[odds].to_numpy(),.2,5.)
    diff=(p.scope_norm-p.fixed01).to_numpy()
    mu=float(np.average(diff,weights=w))
    se=float(np.sqrt(len(w)/(len(w)-1)*np.square(w*(diff-mu)).sum())/w.sum())
    return dict(n=len(w),delta=mu,ci95=[mu-1.96*se,mu+1.96*se],ess=float(w.sum()**2/(w@w)))


def audit():
    choice=load("choice.json")
    if choice["early_sha256"]!=sha("early.json"):
        raise ValueError("Early evidence changed after freeze")
    family=choice["selected_scope"]
    days=load("early.json")["winners"][family]["days"].copy()
    days["3"]=choice["day3"][family]
    q=pd.concat([per_query(d,choice["recipe"]) for d in range(5)],ignore_index=True)
    final=q.loc[q.day==4]
    days["4"]=dict(recipe=choice["recipe"],n=len(final),ndcg=float(final.scope_norm.mean()),v3=float(final.v3.mean()),
                   fixed01=float(final.fixed01.mean()),vs_fixed01=paired_delta(final.scope_norm,final.fixed01),
                   vs_v3=paired_delta(final.scope_norm,final.v3))
    for day,part in q.groupby("day"):
        np.testing.assert_allclose([part.scope_norm.mean(),part.fixed01.mean()],
                                   [days[str(day)]["ndcg"],days[str(day)]["fixed01"]],rtol=0.,atol=1e-14)
    # This file enters only after the selected recipe has been fixed and evaluated.
    reference=pd.read_csv(ROOT/"results_all_days/per_query.csv.gz",usecols=["search_id","day","query_index","blend_1pct"],
                          dtype={"search_id":str})
    attached=q.merge(reference,on=["day","query_index"],validate="one_to_one")
    if len(attached)!=len(q):
        raise ValueError("Incomplete eligible query ID mapping")
    np.testing.assert_allclose(attached.fixed01,attached.blend_1pct,rtol=0.,atol=2e-15)
    odds=pd.read_csv(ROOT/"results_v11/shift/oof_query_odds.csv.gz",dtype={"search_id":str})
    joined=attached.merge(odds,on=["day","search_id"],validate="one_to_one")
    if len(joined)!=len(q):
        raise ValueError("Missing query domain odds")
    propensity={str(d):weighted(part,"per_day_odds") for d,part in joined.groupby("day")}
    propensity["all"]=weighted(joined,"pooled_odds")
    propensity["forward"]=weighted(joined.loc[joined.day>=1],"pooled_odds")
    result=dict(recipe=choice["recipe"],passed_d3=choice["passed"],frozen_sha256=sha("choice.json"),
                days=days,all=aggregate(list(days.values())),forward=aggregate([days[str(d)] for d in range(1,5)]),
                propensity=propensity)
    if choice["passed"] and days["4"]["vs_fixed01"]["mean"]>EPS and result["forward"]["vs_fixed01"]["mean"]>=.0001:
        score=Features("test").predict(choice["recipe"])
        if not np.isfinite(score).all():
            raise ValueError("Nonfinite test scores")
        np.save(OUT/"pred_test.npy", score)
        result["test_scores_sha256"]=sha("pred_test.npy")
    save("audit.json",result)
    table=[dict(day=d,n=r["n"],v3=r["v3"],fixed01=r["fixed01"],scope_norm=r["ndcg"],
                vs_v3=r["vs_v3"]["mean"],vs_fixed01=r["vs_fixed01"]["mean"],propensity_vs_fixed01=propensity[d]["delta"],
                ci95_lower=r["vs_fixed01"]["ci95"][0],ci95_upper=r["vs_fixed01"]["ci95"][1]) for d,r in days.items()]
    pd.DataFrame(table).to_csv(OUT/"days.csv",index=False)
    q.to_csv(OUT/"per_query.csv.gz",index=False,float_format="%.17g")
    print("D4",days["4"]["vs_fixed01"],"all",result["all"],"propensity",propensity["all"],"test",result.get("test_scores_sha256"),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("early","confirm","audit"))
    stage=cli.parse_args().stage
    {"early":early,"confirm":confirm,"audit":audit}[stage]()
