"""Reweight existing tiny action probabilities inside the fixed 99% V3 + 1% tiny blend."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import standardize_by_query
from v8.data import load_split
from v9.fusion import aggregate, assess, tiny_scores

OUT=ROOT/"results_v10/tiny_contacts"
BASELINE={"family":"constant","w":3.0}
FAMILIES=("constant","confidence")
EPS=1e-14


def recipes():
    constants=[dict(family="constant",w=w) for w in (3.,1.5,4.5,0.,6.,9.)]
    gated=[dict(family="confidence",strength=a,threshold=t) for a in (1.5,3.) for t in (1.,0.)]
    return constants+gated


def probabilities(d):
    day=d.name.removeprefix("day")
    if day in ("0","1"):
        dirs=[(ROOT/f"results_all_days/work/day0_fold{i}","split") for i in (0,1)] if day=="0" else [(ROOT/"all_days/work/day1","provenance")]
        probs=np.empty((len(d.rows),3),dtype=np.float32)
        covered=np.zeros(len(d.rows),bool)
        for folder,mapping in dirs:
            raw=np.load(folder/mapping/"test_rows.npy")
            idx=np.searchsorted(d.rows,raw)
            np.testing.assert_array_equal(d.rows[idx],raw)
            if np.unique(idx).size!=len(idx) or covered[idx].any():
                raise ValueError("Duplicated query-fold test rows")
            probs[idx]=np.load(folder/"v6/tiny/probs_test.npy")
            covered[idx]=True
        if not covered.all():
            raise ValueError("Incomplete held-out coverage")
    elif day in ("2","test"):
        stage="test" if day=="test" else "early"
        probs=np.load(ROOT/f"v6/tiny/probs_{stage}.npy")
    else:
        valid=np.flatnonzero(np.load(ROOT/"cache/valid_mask.npy",mmap_mode="r"))
        ix=np.searchsorted(valid,d.rows)
        np.testing.assert_array_equal(valid[ix],d.rows)
        probs=np.load(ROOT/"v6/tiny/probs_valid.npy",mmap_mode="r")[ix]
    if probs.shape!=(len(d.rows),3) or not np.isfinite(probs).all() or probs.min()<0:
        raise ValueError("Invalid [P0,P1,P3] classifier probabilities")
    np.testing.assert_allclose(probs.sum(axis=1),1.,atol=2e-6,rtol=0.)
    return probs


class Features:
    def __init__(self, split, labels=False):
        self.d=d=load_split(split,labels=labels)
        probs=probabilities(d)
        self.p1=probs[:,1]
        self.p3=probs[:,2]
        gain=self.p1+3*self.p3
        np.testing.assert_array_equal(gain,tiny_scores(d))
        self.v3=standardize_by_query(d.group,d.incumbent)
        self.leader=.99*self.v3+.01*standardize_by_query(d.group,gain)
        odds=np.log(np.maximum(self.p3.astype(float),1e-12))-np.log(np.maximum(self.p1.astype(float),1e-12))
        self.conf=standardize_by_query(d.group,odds)

    def predict(self,recipe):
        if recipe==BASELINE:
            return self.leader
        if recipe["family"]=="constant":
            w=recipe["w"]
        elif recipe["family"]=="confidence":
            w=3.+recipe["strength"]*np.clip(self.conf-recipe["threshold"],0.,1.)
        else:
            raise ValueError(recipe)
        return .99*self.v3+.01*standardize_by_query(self.d.group,self.p1+w*self.p3)


def save(name,value):
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/name
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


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
    for family in FAMILIES:
        pool=[r for r in trials if r["recipe"]["family"]==family and
              r["pooled"]["vs_fixed01"]["mean"]>EPS and r["pooled"]["positive_days"]>=2]
        winners[family]=max(pool,key=lambda r:r["pooled"]["vs_fixed01"]["mean"]) if pool else trials[0]
    save("early.json",dict(trials=trials,winners=winners))
    print("Early",[(f,r["recipe"],r["pooled"]["vs_fixed01"]["mean"]) for f,r in winners.items()],flush=True)


def confirm():
    early_result=load("early.json")
    winners=early_result["winners"]
    records=assess(Features(3,labels=True),[winners[f]["recipe"] for f in FAMILIES],include_folds=True)
    rows=dict(zip(FAMILIES,records))
    for f,r in rows.items():
        r["early_delta"]=winners[f]["pooled"]["vs_fixed01"]["mean"]
        r["fold_wins"]=sum(fold["mean"]>EPS for fold in r["fold_delta"].values())
        r["passed"]=r["early_delta"]>EPS and r["vs_fixed01"]["mean"]>EPS and r["fold_wins"]>=3
    passing=[f for f,r in rows.items() if r["passed"]]
    selected=max(passing or FAMILIES,key=lambda f:rows[f]["vs_fixed01"]["mean"] if passing else rows[f]["early_delta"])
    result=dict(selected_family=selected,recipe=rows[selected]["recipe"],passed=bool(passing),day3=rows,
                early_sha256=sha("early.json"),rule="If no D3 pass, the largest early winner remains diagnostic only.")
    save("choice.json",result)
    print("D3",selected,result["passed"],[(f,r["recipe"],r["vs_fixed01"]["mean"],r["fold_wins"]) for f,r in rows.items()],flush=True)


def packed_test(recipe):
    sys.path.extend([str(ROOT/"v3"),str(ROOT/"v2")])
    from v3.release import PackingReference, template_order
    from data.pack_submission import pack_submission,align_predictions
    x=Features("test")
    score=x.predict(recipe)
    keys=["search_id","item_id"]
    test=pd.read_csv(ROOT/"data/test.csv.gz",usecols=keys,dtype=str,keep_default_na=False)[keys]
    template=pd.read_csv(ROOT/"data/sample_submission.csv",dtype={k:str for k in keys},keep_default_na=False)
    aligned=template_order(test,template,score)
    official=pack_submission(align_predictions(test,aligned))
    temp=OUT/"submission-top10.tmp"
    temp.write_text(official,encoding="ascii")
    ref=PackingReference(test)
    new=ref.verify(temp,score)
    old=ref.verify(ROOT/"results_v7/fixed01/submission-top10.txt",x.leader)
    temp.replace(OUT/"submission-top10.txt")
    np.save(OUT/"pred_test.npy",score)
    return dict(test_rows=len(score),verified_positions=len(new),test_queries=len(ref.sizes),
                changed_top10_order=int(np.logical_or.reduceat(old!=new,ref.top_starts).sum()),
                packed_sha256=sha("submission-top10.txt"),scores_sha256=sha("pred_test.npy"))


def audit():
    choice=load("choice.json")
    if choice["early_sha256"]!=sha("early.json"):
        raise ValueError("Early evidence changed after freeze")
    f=choice["selected_family"]
    days=load("early.json")["winners"][f]["days"].copy()
    days["3"]=choice["day3"][f]
    days["4"]=assess(Features(4,labels=True),[choice["recipe"]])[0]
    result=dict(recipe=choice["recipe"],passed_d3=choice["passed"],frozen_sha256=sha("choice.json"),
                days=days,all=aggregate(list(days.values())),forward=aggregate([days[str(d)] for d in range(1,5)]))
    if choice["passed"] and days["4"]["vs_fixed01"]["mean"]>EPS:
        result["test"]=packed_test(choice["recipe"])
    save("audit.json",result)
    table=[dict(day=d,n=r["n"],v3=r["v3"],fixed01=r["fixed01"],tiny_contacts=r["ndcg"],
                vs_v3=r["vs_v3"]["mean"],vs_fixed01=r["vs_fixed01"]["mean"],
                ci95_lower=r["vs_fixed01"]["ci95"][0],ci95_upper=r["vs_fixed01"]["ci95"][1]) for d,r in days.items()]
    pd.DataFrame(table).to_csv(OUT/"days.csv",index=False)
    print("D4",days["4"]["vs_fixed01"],"all",result["all"],"packed",result.get("test"),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("early","confirm","audit"))
    stage=cli.parse_args().stage
    {"early":early,"confirm":confirm,"audit":audit}[stage]()
