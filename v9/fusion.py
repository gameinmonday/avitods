"""Small fixed ranking-fusion experiment. Run stages early, confirm, audit in order."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, group_starts, paired_delta, standardize_by_query
from v8.data import load_split

OUT = ROOT / "results_v9/fusion"
FAMILIES = ("rrf", "clipped", "top_residual")
LEADER = {"family": "fixed01"}
EPS = 1e-14


def grid():
    return {
        "rrf": [dict(family="rrf", k=k, share=s) for s in (.1,.25,.5) for k in (3,10,30)],
        "clipped": [dict(family="clipped", limit=l, share=s) for s in (.01,.025,.05) for l in (2,1)],
        "top_residual": [dict(family="top_residual", decay=l, strength=s) for s in (.025,.05,.10) for l in (5,10)]
    }


def save(filename, value):
    OUT.mkdir(parents=True, exist_ok=True)
    file = OUT/filename
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    tmp.replace(file)


def read(filename):
    return json.loads((OUT/filename).read_text())


def tiny_scores(d):
    n = d.name.removeprefix("day")
    if n in ("0","1"):
        path = ROOT/"results_all_days/input"/f"day{n}"
        np.testing.assert_array_equal(np.load(path/"rows.npy"), d.rows)
        return np.load(path/"tiny.npy")
    if n in ("2","test"):
        path = "early" if n=="2" else "test"
        return np.load(ROOT/f"v6/tiny/pred_{path}.npy")
    valid = np.flatnonzero(np.load(ROOT/"cache/valid_mask.npy", mmap_mode="r"))
    ix = np.searchsorted(valid, d.rows)
    np.testing.assert_array_equal(valid[ix], d.rows)
    return np.load(ROOT/"v6/tiny/pred_valid.npy", mmap_mode="r")[ix]


class Features:
    def __init__(self, split, labels=False):
        self.d = d = load_split(split, labels=labels)
        tiny = tiny_scores(d)
        if tiny.shape != d.rows.shape or not np.isfinite(tiny).all():
            raise ValueError("Invalid aligned tiny scores")
        self.v3 = standardize_by_query(d.group, d.incumbent)
        self.tiny = standardize_by_query(d.group, tiny)
        self.leader = .99*self.v3 + .01*self.tiny
        starts = group_starts(d.group)
        sizes = np.diff(np.r_[starts, len(d.rows)])
        self.size = np.repeat(sizes,sizes)
        self.ordinal = np.arange(len(d.rows))-np.repeat(starts,sizes)+1
        self.ranks = {}
        self.consensus = {}

    def rank(self, name):
        if name not in self.ranks:
            if name=="v3":
                scores=self.d.incumbent
            elif name=="tiny":
                scores=self.tiny
            else:
                scores=self.d.raw[:,name]
            order = np.lexsort((self.d.item,-scores,self.d.group))
            ranks = np.empty(len(order), dtype=np.int32)
            ranks[order] = self.ordinal
            self.ranks[name] = ranks
        return self.ranks[name]

    def reciprocal(self, k):
        if k not in self.consensus:
            d=self.d
            h=d.share[d.config]
            weighted=np.zeros(len(d.group))
            for j in range(7):
                weighted += d.v2_weights[d.config,j]/(k+self.rank(j))
            weighted=.99*((1-h)*weighted+h/(k+self.rank(7)))+.01/(k+self.rank("tiny"))
            self.consensus[k]=standardize_by_query(d.group,weighted)
        return self.consensus[k]

    def predict(self, recipe):
        family=recipe["family"]
        if family=="fixed01":
            return self.leader
        if family=="rrf":
            a=recipe["share"]
            return (1-a)*self.leader+a*self.reciprocal(recipe["k"])
        if family=="clipped":
            a,cap=recipe["share"],recipe["limit"]
            return (1-a)*self.v3+a*np.clip(self.tiny,-cap,cap)
        if family=="top_residual":
            rank=self.rank("v3")
            # Positive where tiny promoted an item relative to V3; bounded in [-1,1].
            residual=(rank-self.rank("tiny"))/np.maximum(self.size-1,1)
            top=np.exp(-(rank-1)/recipe["decay"])
            return self.leader+recipe["strength"]*top*residual
        raise ValueError(family)


def assess(features, recipes, include_folds=False):
    d=features.d
    m=PreparedNDCG(d.group,d.item,d.y)
    include=m.ideal>0
    folds=d.fold[m.starts][include]
    def per(pred):
        return m.per_query(pred)[include]
    old=per(d.incumbent)
    leader=per(features.leader)
    records=[]
    for recipe in recipes:
        scores=per(features.predict(recipe))
        r=dict(recipe=recipe,n=len(old),ndcg=float(scores.mean()),v3=float(old.mean()),fixed01=float(leader.mean()),
               vs_fixed01=paired_delta(scores,leader),vs_v3=paired_delta(scores,old))
        if include_folds:
            r["fold_delta"]={str(f):paired_delta(scores[folds==f],leader[folds==f]) for f in np.unique(folds)}
        records.append(r)
    return records


def aggregate(rows):
    n=sum(r["n"] for r in rows)
    ndcg=sum(r["n"]*r["ndcg"] for r in rows)/n
    def paired(name):
        stats=[(r["n"],r[name]["mean"],(r[name]["ci95"][1]-r[name]["mean"])*np.sqrt(r["n"])/1.96) for r in rows]
        mean=sum(size*m for size,m,s in stats)/n
        variance=sum((size-1)*s*s+size*(m-mean)**2 for size,m,s in stats)/(n-1)
        radius=1.96*np.sqrt(variance/n)
        return dict(n=n,mean=mean,ci95=[mean-radius,mean+radius])
    return dict(n=n,ndcg=ndcg, vs_fixed01=paired("vs_fixed01"),vs_v3=paired("vs_v3"),
                positive_days=sum(r["vs_fixed01"]["mean"]>EPS for r in rows))


def early():
    g=grid()
    recipes=[LEADER]+sum(list(g.values()),[])
    by_day={str(day):assess(Features(day,labels=True),recipes) for day in (0,1,2)}
    records=[]
    for j,recipe in enumerate(recipes):
        days={d:rows[j] for d,rows in by_day.items()}
        records.append(dict(recipe=recipe,days=days,pooled=aggregate(list(days.values()))))
    winners={}
    for family in FAMILIES:
        pool=[r for r in records[1:] if r["recipe"]["family"]==family and
              r["pooled"]["vs_fixed01"]["mean"]>EPS and r["pooled"]["positive_days"]>=2]
        winners[family]=max(pool,key=lambda r:r["pooled"]["vs_fixed01"]["mean"]) if pool else records[0]
    save("early.json",dict(trials=records,winners=winners))
    print("Early", {f:(r["recipe"],r["pooled"]["vs_fixed01"]["mean"]) for f,r in winners.items()},flush=True)


def confirm():
    early_result=read("early.json")
    winners=early_result["winners"]
    fields=Features(3,labels=True)
    records=assess(fields,[winners[f]["recipe"] for f in FAMILIES],include_folds=True)
    ok=[]
    for family,r in zip(FAMILIES,records):
        r["early_delta"]=winners[family]["pooled"]["vs_fixed01"]["mean"]
        r["fold_wins"]=sum(f["mean"]>EPS for f in r["fold_delta"].values())
        r["passed"]=r["early_delta"]>EPS and r["vs_fixed01"]["mean"]>EPS and r["fold_wins"]>=3
        if r["passed"]:
            ok.append(family)
    d=dict(zip(FAMILIES,records))
    winner=max(ok or FAMILIES,key=lambda f:d[f]["vs_fixed01"]["mean"] if ok else d[f]["early_delta"])
    result=dict(selected_family=winner,recipe=d[winner]["recipe"],passed=bool(ok),day3=d,
                rule="If no D3 pass, the largest early winner remains diagnostic only.",
                early_sha256=hashlib.sha256((OUT/"early.json").read_bytes()).hexdigest())
    save("choice.json",result)
    print("D3",winner,result["recipe"], [(k,r["vs_fixed01"]["mean"],r["fold_wins"]) for k,r in d.items()],flush=True)


def audit():
    choice=read("choice.json")
    if hashlib.sha256((OUT/"early.json").read_bytes()).hexdigest()!=choice["early_sha256"]:
        raise ValueError("Early evidence changed after freeze")
    family=choice["selected_family"]
    selected=read("early.json")["winners"][family]
    records=selected["days"].copy()
    records["3"]=choice["day3"][family]
    records["4"]=assess(Features(4,labels=True),[choice["recipe"]])[0]
    results=dict(recipe=choice["recipe"],passed_d3=choice["passed"],days=records,
                 forward=aggregate([records[str(i)] for i in (1,2,3,4)]),all=aggregate(list(records.values())),
                 frozen_sha256=hashlib.sha256((OUT/"choice.json").read_bytes()).hexdigest())
    eligible=choice["passed"] and records["4"]["vs_fixed01"]["mean"]>EPS
    if eligible:
        scores=Features("test").predict(choice["recipe"])
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite test scores")
        np.save(OUT/"pred_test.npy",scores)
        results["test_scores_sha256"]=hashlib.sha256((OUT/"pred_test.npy").read_bytes()).hexdigest()
    save("audit.json",results)
    table=[]
    for day,r in records.items():
        table.append(dict(day=day,eligible_queries=r["n"],v3=r["v3"],fixed01=r["fixed01"],fusion=r["ndcg"],
                          delta_vs_fixed01=r["vs_fixed01"]["mean"],ci95_lower_vs_fixed01=r["vs_fixed01"]["ci95"][0],
                          ci95_upper_vs_fixed01=r["vs_fixed01"]["ci95"][1],delta_vs_v3=r["vs_v3"]["mean"]))
    pd.DataFrame(table).to_csv(OUT/"days.csv",index=False)
    print("D4",records["4"],"test_scores",eligible,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("early","confirm","audit"))
    stage=cli.parse_args().stage
    {"early":early,"confirm":confirm,"audit":audit}[stage]()
