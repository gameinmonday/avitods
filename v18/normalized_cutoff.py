"""Use IDCG-adjusted micro-model utility when its two heads disagree."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, paired_delta
from v10.expected_ndcg import utility
from v10.tiny_contacts import probabilities
from v15.metric_boundary import Boundary

OUT=ROOT/"results_v18/normalized_cutoff"
SPEC={
    "v15_cap":0.25,
    "maximum_gap":0.17,
    "votes_required":6,
    "required_utility_ratio":1.08,
    "source_ranks":[11,12],
    "rule":"When V15 does not already exchange rank 10, additionally require at least six model votes and higher expected IDCG-normalized tiny utility. Choose the highest utility ratio.",
    "scope":"One predeclared historical diagnostic. No fit or threshold selection.",
}


def adjust(bench):
    base,done=bench.predict(SPEC["v15_cap"])
    d=bench.d
    probs=probabilities(d)
    value,_=utility(d.group,probs[:,1],probs[:,2])
    win=np.zeros(len(done),dtype=float)
    a=np.full(len(done),-1,dtype=np.int64)
    b=a.copy()
    scores=bench.v12[bench.order]
    ties=np.zeros(len(scores),dtype=bool)
    match=(np.diff(scores)==0)&(np.diff(d.group[bench.order])==0)
    ties[:-1]|=match
    ties[1:]|=match
    for rank in SPEC["source_ranks"]:
        keys=np.flatnonzero(~done&(bench.sizes>=rank))
        si=bench.starts[keys]+9
        sj=bench.starts[keys]+rank-1
        i,j=bench.order[si],bench.order[sj]
        votes=(d.raw[j]>d.raw[i]).sum(axis=1)
        ratio=value[j]/np.maximum(value[i],1e-12)
        useful=(votes>=SPEC["votes_required"]) & (ratio>=SPEC["required_utility_ratio"]) & (
            ratio>win[keys]) & (scores[si]-scores[sj]<=SPEC["maximum_gap"]) & ~ties[si] & ~ties[sj]
        a[keys[useful]],b[keys[useful]]=i[useful],j[useful]
        win[keys[useful]]=ratio[useful]
    affected=win>0
    a,b=a[affected],b[affected]
    result=base.copy()
    result[a],result[b]=base[b],base[a]
    return result,base,affected


def summarize(rows):
    return {"n":len(rows),
            **{name:float(rows[name].mean()) for name in ("blend99","v12","v15","candidate")},
            **{f"vs_{name}":paired_delta(rows.candidate,rows[name]) for name in ("blend99","v12","v15")},
            "swaps":int(rows.swapped.sum())}


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"choice.json").write_text(json.dumps(SPEC,indent=2))
    basis=pd.read_csv(ROOT/"results_v15/metric/per_query.csv.gz",float_precision="round_trip")
    days={}
    for day in range(5):
        d=Boundary(day,labels=True)
        changed,base,swaps=adjust(d)
        m=PreparedNDCG(d.d.group,d.d.item,d.d.y)
        good=m.ideal>0
        frame=pd.DataFrame(dict(query_index=m.group_ids[good],day=day,
                                blend99=m.per_query(d.blend99)[good],v12=m.per_query(d.v12)[good],
                                v15=m.per_query(base)[good],candidate=m.per_query(changed)[good],
                                swapped=swaps[good]))
        expected=basis[basis.day==day].set_index("query_index").loc[frame.query_index]
        np.testing.assert_allclose(frame.v15,expected.candidate,atol=2e-15,rtol=0)
        np.testing.assert_allclose(frame.v12,expected.v12,atol=2e-15,rtol=0)
        days[str(day)]=frame
        print(day,summarize(frame)["vs_v15"],summarize(frame)["swaps"],flush=True)
    full=pd.concat(days.values(),ignore_index=True)
    full.to_csv(OUT/"per_query.csv.gz",index=False,float_format="%.17g")
    doc={"days":{key:summarize(frame) for key,frame in days.items()},"all":summarize(full),
         "days3_4":summarize(full[full.day>=3])}
    (OUT/"report.json").write_text(json.dumps(doc,indent=2))
    print(doc["all"],flush=True)


if __name__=="__main__":
    main()
