"""One fixed contact-aware exchange among the first two results."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, paired_delta
from v10.tiny_contacts import probabilities
from v15.metric_boundary import Boundary

OUT=ROOT/"results_v16/contact_top1"
SPEC={
    "boundary_cap":0.25,
    "maximum_top_pair_gap":0.12,
    "minimum_votes":5,
    "minimum_contact_ratio":1.5,
    "minimum_action_ratio":0.90,
    "policy":"Swap positions 1 and 2 only if they have unique V12 scores and all criteria pass. Positions 10–12 follow frozen V15.",
    "protocol":"One fixed follow-up to V15. All historical days shown. Prior trials used these dates.",
}


def predict(data,boundary):
    first=data.order[data.starts[data.sizes>=2]]
    second=data.order[data.starts[data.sizes>=2]+1]
    d=data.d
    probs=probabilities(d)
    activity=probs[:,1]+probs[:,2]
    tied_third=np.zeros(len(data.starts),dtype=bool)
    valid_third=data.sizes>=3
    third_start=data.starts[valid_third]
    tied_third[valid_third] = data.v12[data.order[third_start+1]] == data.v12[data.order[third_start+2]]
    gap=data.v12[first]-data.v12[second]
    swap=(gap>0)&(gap<=SPEC["maximum_top_pair_gap"])&~tied_third[data.sizes>=2]
    swap&=(d.raw[second]>d.raw[first]).sum(axis=1)>=SPEC["minimum_votes"]
    swap&=(probs[second,2]>probs[first,2]*SPEC["minimum_contact_ratio"]) & (
        activity[second]>=activity[first]*SPEC["minimum_action_ratio"])
    first,second=first[swap],second[swap]
    changed=np.zeros(len(data.starts),dtype=bool)
    changed[np.flatnonzero(data.sizes>=2)[swap]]=True
    result=boundary.copy()
    result[first],result[second]=boundary[second],boundary[first]
    return result,changed


def stats(frame):
    return {"n":len(frame),
            **{name:float(frame[name].mean()) for name in ("blend99","v12","v15","candidate")},
            **{f"vs_{name}":paired_delta(frame.candidate,frame[name]) for name in ("blend99","v12","v15")},
            "swaps":int(frame.swapped.sum())}


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    choice=json.loads((ROOT/"results_v15/metric/choice.json").read_text())
    if not choice["passed"] or float(choice["cap"])!=SPEC["boundary_cap"]:
        raise ValueError("V15 reference differs from the frozen recipe")
    (OUT/"choice.json").write_text(json.dumps(SPEC,indent=2))
    original=pd.read_csv(ROOT/"results_v15/metric/per_query.csv.gz",float_precision="round_trip")
    days={}
    for day in range(5):
        d=Boundary(day,labels=True)
        b,_=d.predict(SPEC["boundary_cap"])
        result,changed=predict(d,b)
        m=PreparedNDCG(d.d.group,d.d.item,d.d.y)
        good=m.ideal>0
        frame=pd.DataFrame(dict(query_index=m.group_ids[good],day=day,
                                blend99=m.per_query(d.blend99)[good],v12=m.per_query(d.v12)[good],
                                v15=m.per_query(b)[good],candidate=m.per_query(result)[good],
                                swapped=changed[good]))
        expected=original.loc[original.day==day].set_index("query_index").loc[frame.query_index]
        np.testing.assert_allclose(frame.v15,expected.candidate,atol=2e-15,rtol=0)
        np.testing.assert_allclose(frame.v12,expected.v12,atol=2e-15,rtol=0)
        days[str(day)]=frame
        print(day,stats(frame)["vs_v15"],stats(frame)["swaps"],flush=True)
    full=pd.concat(days.values(),ignore_index=True)
    full.to_csv(OUT/"per_query.csv.gz",index=False,float_format="%.17g")
    doc={"days":{key:stats(frame) for key,frame in days.items()},"all":stats(full),
         "days3_4":stats(full[full.day>=3])}
    (OUT/"report.json").write_text(json.dumps(doc,indent=2))
    print(doc["all"],flush=True)


if __name__=="__main__":
    main()
