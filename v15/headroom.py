"""Measure where V12 loses linear NDCG@10 relative to a label-based oracle."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, blend_scores, group_starts
from v9.pctr_gate import references
from v12.text_margin import predict as text_margin

OUT = ROOT / "results_v15/headroom"
CUTOFFS = (10, 12, 16, 25)


def points(positives, contacts, prefix):
    return prefix[np.minimum(positives, 10)] + 2 * prefix[np.minimum(contacts, 10)]


def query_scores(group, item, y, score):
    order = np.lexsort((item, -score, group))
    starts = group_starts(group)
    sizes = np.diff(np.r_[starts, len(group)])
    ranks = np.arange(len(group)) - np.repeat(starts, sizes)
    labels = y[order]
    metric = PreparedNDCG(group,item,y)
    good = metric.ideal > 0
    prefix = np.r_[0, np.cumsum(1/np.log2(2+np.arange(10)))]
    scores = {"ndcg": metric.per_query(score)[good]}
    for k in CUTOFFS:
        contacts = np.add.reduceat((ranks<k)&(labels==3), starts)
        positives = np.add.reduceat((ranks<k)&(labels>0), starts)
        scores[f"oracle{k}"] = points(positives[good],contacts[good], prefix)/metric.ideal[good]
        scores[f"no_hit{k}"] = positives[good]==0
    scores["n_contact"] = np.add.reduceat(labels==3,starts)[good]
    scores["n_positive"] = np.add.reduceat(labels>0,starts)[good]
    return pd.DataFrame(scores)


def describe(q):
    known = ("ndcg", *(f"oracle{k}" for k in CUTOFFS), *(f"no_hit{k}" for k in CUTOFFS))
    return {"n": len(q), **{name: float(q[name].mean()) for name in known}}


def main():
    days = np.load(ROOT/"cache/day_train.npy",mmap_mode="r")
    phrases = np.load(ROOT/"results_v9/text/phrase_train.npy",mmap_mode="r")
    all_days={}
    for d in range(5):
        g,item,y,v3,tiny,_,_=references(d)
        score=text_margin(g,item,blend_scores(g,v3,tiny,.01),phrases[days==d])
        all_days[d] = query_scores(g,item,y,score)
    data = pd.concat(all_days, names=["day"]).reset_index(level="day")
    subsets = {"all": data, "days3_4": data[data.day>=3],
               "all_single_positive": data[data.n_positive==1],
               "all_contact":data[data.n_contact>0]}
    result = {"days": {str(d):describe(t) for d,t in all_days.items()},
              **{name: describe(frame) for name,frame in subsets.items()},
              "method": "Each oracle ranks by original linear 0/1/3 gains among the top K V12 candidates. This is diagnostic only and never used to produce test scores."}
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"report.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({name:result[name] for name in subsets},indent=2))


if __name__=="__main__":
    main()
