"""Reweight previously frozen V12 search NDCGs using the archived V11 domain ratios."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results_v12/text_margin"
SHIFT=ROOT/"results_v11/shift"

def read(rel,cols):
    return pd.read_csv(rel,usecols=cols,dtype={"search_id":str},float_precision="round_trip")

def fingerprint(path):
    with open(path,"rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def summarize(rows,clip):
    if clip is None:
        w=np.ones(len(rows))
    else:
        w=np.clip(rows.pooled_odds.to_numpy(),*clip)
    score=float(np.average(rows.candidate,weights=w))
    stats={"n":len(rows),"ess":float(w.sum()**2/np.square(w).sum()),"v12":score}
    for ref in ("blend99","v9"):
        delta=(rows.candidate-rows[ref]).to_numpy()
        point=float(np.average(delta,weights=w))
        se=np.sqrt(len(w)/(len(w)-1)*np.sum((w*(delta-point))**2))/w.sum()
        stats[ref]={"score":float(np.average(rows[ref],weights=w)),"difference":point,
                    "ci95":[point-1.96*se,point+1.96*se]}
    return stats

def main():
    key=["day","query_index"]
    scores_file=OUT/"per_query.csv.gz"
    odds_file=SHIFT/"oof_query_odds.csv.gz"
    scores=read(scores_file,key+["blend99","v9","candidate"])
    identities=read(ROOT/"results_all_days/per_query.csv.gz",key+["search_id","blend_1pct"])
    v9=read(ROOT/"results_v9/text/per_query.csv.gz",key+["anchor","candidate"]).rename(columns={"candidate":"old_text"})
    odds=read(odds_file,["day","search_id","pooled_odds"])
    d=scores.merge(identities,on=key,validate="one_to_one").merge(v9,on=key,validate="one_to_one").merge(
        odds,on=["day","search_id"],validate="one_to_one")
    if len(d)!=31292 or not np.isfinite(d.pooled_odds).all(): raise ValueError("Missing query/ratio")
    for a,b in (("blend99","blend_1pct"),("v9","old_text"),("anchor","blend99")):
        np.testing.assert_allclose(d[a],d[b],rtol=0,atol=2e-15)
    policy=json.loads((SHIFT/"report.json").read_text())["method"]["clips"]
    result={"scope":"Apply the same historical all-training-days versus test OOF ratios to each eligible row. Days 3+4 restrict this existing weighted sample. No new classifier, ranking fit, or weight selection.",
            "ci":"Independent-query paired sandwich intervals conditional on the fixed OOF ratios.",
            "clips":policy,"sha256":{"v12_scores":fingerprint(scores_file),"frozen_odds":fingerprint(odds_file)},"results":{}}
    for name,rows in (("days0_4",d),("days3_4",d[d.day>=3])):
        result["results"][name]={kind:summarize(rows,clip) for kind,clip in {"unweighted":None,**policy}.items()}
    output=OUT/"shift.json"
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for spl,rows in result["results"].items():
        for label,s in rows.items():
            print(spl,label,round(s["ess"]),f'{s["v12"]:.8f}',s["blend99"],s["v9"])

if __name__=="__main__":
    main()
