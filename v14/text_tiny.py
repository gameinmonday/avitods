"""Limit the text bonus when the independently trained micro model disagrees."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, blend_scores, paired_delta, standardize_by_query
from v9.pctr_gate import references
from v12.text_margin import predict as text_margin

OUT=ROOT/"results_v14/text_tiny"
SPEC={
    "rule": "Scale only a positive V12 text bonus by 0.6 to 1.0 using the z-score of tiny. Keep all explicit penalties.",
    "factor": "0.8 + 0.2 * clip(z_tiny, -1, 1)",
    "comparisons": ["V3", "99/1", "V12"],
    "evaluation": "One frozen diagnostic on the same historic days used in predecessor experiments.",
}


def predict(group,item,anchor,phrase,tiny):
    residual=text_margin(group,item,anchor,phrase)-anchor
    factor=0.8+0.2*standardize_by_query(group,tiny).clip(-1,1)
    return anchor+np.maximum(residual,0)*factor+np.minimum(residual,0)


def summary(frame):
    result={name:float(frame[name].mean()) for name in ("v3","blend99","v12","candidate")}
    result["n"]=len(frame)
    result["diff"]={name:paired_delta(frame.candidate,frame[name]) for name in ("v3","blend99","v12")}
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"choice.json").write_text(json.dumps(SPEC,indent=2))
    q=pd.read_csv(ROOT/"results_v12/text_margin/per_query.csv.gz",
                  usecols=["query_index","day","blend99","candidate"]).rename(columns={"candidate":"v12"})
    src=np.load(ROOT/"results_v9/text/phrase_train.npy",mmap_mode="r")
    weekdays=np.load(ROOT/"cache/day_train.npy",mmap_mode="r")
    days=[]
    for day in range(5):
        group,item,y,v3,tiny,_,_=references(day)
        phrase=src[weekdays==day]
        anchor=blend_scores(group,v3,tiny,.01)
        m=PreparedNDCG(group,item,y)
        use=m.ideal>0
        frame=pd.DataFrame({"day":day,"query_index":m.group_ids[use],
                            "v3":m.per_query(v3)[use],"blend99":m.per_query(anchor)[use],
                            "v12":m.per_query(text_margin(group,item,anchor,phrase))[use],
                            "candidate":m.per_query(predict(group,item,anchor,phrase,tiny))[use]})
        expected=q[q.day==day].set_index("query_index").loc[frame.query_index]
        np.testing.assert_allclose(frame[["blend99","v12"]],expected[["blend99","v12"]],atol=1e-14,rtol=0)
        days.append(frame)
    frame=pd.concat(days,ignore_index=True)
    frame.to_csv(OUT/"per_query.csv.gz",index=False,float_format="%.17g")
    doc={"days":{str(i):summary(d) for i,d in enumerate(days)},"all":summary(frame),
         "days1_4":summary(frame[frame.day>0])}
    (OUT/"report.json").write_text(json.dumps(doc,indent=2))
    print(doc["all"],flush=True)


if __name__=="__main__":
    main()
