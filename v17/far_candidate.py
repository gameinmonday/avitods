"""Expand V15's narrow boundary only in searches with compressed pCTR scores."""
import hashlib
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

OUT=ROOT/"results_v17/far_candidate"
SPEC={
    "v15_cap":0.25,
    "only_if_v15_already_swapped":False,
    "source_ranks":[13,14,15,16],
    "target_rank":10,
    "pctr_std_mean_max":0.26,
    "maximum_v12_gap":0.35,
    "votes_required":6,
    "minimum_contact_ratio":1.15,
    "also_require_higher_tiny_action_probability":True,
    "selection":"One preset diagnostic on historical days. Rank 10 only. Highest votes, then the earliest source rank.",
}


def predict(x,pctr):
    prior,changed=x.predict(SPEC["v15_cap"])
    ratios=np.add.reduceat(pctr.astype("float64"),x.starts)/x.sizes
    centered=pctr-np.repeat(ratios,x.sizes)
    spread=np.sqrt(np.add.reduceat(centered**2,x.starts)/x.sizes)
    queries=(~changed)&(ratios>0)&(spread<=SPEC["pctr_std_mean_max"]*ratios)
    probs=probabilities(x.d)
    action=probs[:,1]+probs[:,2]
    selected=np.zeros(len(x.starts),dtype=np.int8)
    ties=np.zeros(len(prior),dtype=bool)
    match=(np.diff(x.v12[x.order])==0)&(np.diff(x.d.group[x.order])==0)
    ties[:-1]|=match
    ties[1:]|=match
    src=np.full(len(x.starts),-1,dtype=np.int64)
    dest=np.full(len(x.starts),-1,dtype=np.int64)
    for rank in SPEC["source_ranks"]:
        keys=np.flatnonzero(queries&(x.sizes>=rank))
        a=x.starts[keys]+(SPEC["target_rank"]-1)
        b=x.starts[keys]+(rank-1)
        current=x.order[a]
        candidate=x.order[b]
        votes=(x.d.raw[candidate]>x.d.raw[current]).sum(axis=1)
        match=(votes>=SPEC["votes_required"])&(votes>selected[keys])
        match&=(x.v12[current]-x.v12[candidate]<=SPEC["maximum_v12_gap"])&~ties[a]&~ties[b]
        match&=(action[candidate]>action[current]) & (
            probs[candidate,2]>probs[current,2]*SPEC["minimum_contact_ratio"])
        selected[keys[match]]=votes[match]
        src[keys[match]]=candidate[match]
        dest[keys[match]]=current[match]
    swapped=selected>0
    src,dest=src[swapped],dest[swapped]
    result=prior.copy()
    result[src],result[dest]=prior[dest],prior[src]
    return result,prior,swapped


def report(rows):
    return {"n":len(rows),
            **{name:float(rows[name].mean()) for name in ("blend99","v12","v15","candidate")},
            **{f"vs_{name}":paired_delta(rows.candidate,rows[name]) for name in ("blend99","v12","v15")},
            "swaps":int(rows.swapped.sum())}


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    spec=OUT/"choice.json"
    spec.write_text(json.dumps(SPEC,indent=2))
    basis=pd.read_csv(ROOT/"results_v15/metric/per_query.csv.gz",float_precision="round_trip")
    features=np.load(ROOT/"cache/X_train.npy",mmap_mode="r")
    names=json.loads((ROOT/"cache/names.json").read_text())
    pctr=features[:,names.index("pctr")]
    days={}
    for day in range(5):
        d=Boundary(day,labels=True)
        changed,prior,swaps=predict(d,pctr[d.d.rows])
        m=PreparedNDCG(d.d.group,d.d.item,d.d.y)
        good=m.ideal>0
        frame=pd.DataFrame(dict(query_index=m.group_ids[good],day=day,
                                blend99=m.per_query(d.blend99)[good],v12=m.per_query(d.v12)[good],
                                v15=m.per_query(prior)[good],candidate=m.per_query(changed)[good],
                                swapped=swaps[good]))
        expected=basis[basis.day==day].set_index("query_index").loc[frame.query_index]
        np.testing.assert_allclose(frame.v15,expected.candidate,atol=2e-15,rtol=0)
        np.testing.assert_allclose(frame.v12,expected.v12,atol=2e-15,rtol=0)
        days[str(day)]=frame
        print(day,report(frame)["vs_v15"],report(frame)["swaps"],flush=True)
    full=pd.concat(days.values(),ignore_index=True)
    full.to_csv(OUT/"per_query.csv.gz",index=False,float_format="%.17g")
    doc={"frozen_sha256":hashlib.sha256(spec.read_bytes()).hexdigest(),
         "days":{key:report(frame) for key,frame in days.items()},"all":report(full),
         "days3_4":report(full[full.day>=3])}
    (OUT/"report.json").write_text(json.dumps(doc,indent=2))
    print(doc["all"],flush=True)


if __name__=="__main__":
    main()
