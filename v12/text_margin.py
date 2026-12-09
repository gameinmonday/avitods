"""Restrict a model-number signal to adjacent rank scores that can plausibly swap."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, group_starts, paired_delta
from v9.pctr_gate import make_predictors, references

OUT = ROOT / "results_v12/text_margin"
SPEC = {
    "rule": "The original text adjustment uses +0.15*phrase. Keep only the part that requires more than a generic contiguous phrase, and reduce the residual on rows separated from both neighbors.",
    "text_background": 0.35,
    "maximum_text_scale": 0.15,
    "margin_temperature": 0.40,
    "primary_reference": "99% V3 + 1% tiny",
    "additional_references": ["V3", "V9 full text correction"],
    "evaluation": "One fixed formula. All five historical days; no selection on this table.",
}

def predict(group, item, anchor, phrase):
    # The contiguous-phrase term contributes at most 0.35. Preserve explicit
    # negatives and only the positive evidence beyond that term.
    model_match = np.maximum(phrase - SPEC["text_background"], 0) + np.minimum(phrase, 0)
    order = np.lexsort((item, -anchor, group))
    sorted_scores = anchor[order]
    sorted_groups = group[order]
    neighbor_gap = np.where(sorted_groups[1:] == sorted_groups[:-1],
                            sorted_scores[:-1] - sorted_scores[1:], np.inf)
    gap = np.empty(len(anchor))
    gap[order] = np.minimum(np.r_[np.inf, neighbor_gap],np.r_[neighbor_gap,np.inf])
    scale = SPEC["maximum_text_scale"] * np.exp(-gap/SPEC["margin_temperature"])
    return anchor + scale*model_match


def summarize(frame):
    names=["v3","blend99","v9","candidate"]
    return {"n":len(frame), **{name:float(frame[name].mean()) for name in names},
            "differences":{name:paired_delta(frame.candidate,frame[name]) for name in names[:-1]}}


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    spec = OUT/"choice.json"
    spec.write_text(json.dumps(SPEC,indent=2))
    old = pd.read_csv(ROOT/"results_v9/text/per_query.csv.gz",
                      usecols=["query_index","day","candidate"]).rename(columns={"candidate":"v9"})
    raw_phrase = np.load(ROOT/"results_v9/text/phrase_train.npy",mmap_mode="r")
    raw_days = np.load(ROOT/"cache/day_train.npy",mmap_mode="r")
    output=[]
    for day in range(5):
        group,item,y,v3,tiny,pctr,_ = references(day)
        phrase=raw_phrase[raw_days==day]
        anchor=make_predictors(group,v3,tiny,pctr)[0]
        m=PreparedNDCG(group,item,y)
        good=m.ideal>0
        frame=pd.DataFrame({"query_index":m.group_ids[good],"day":day,"v3":m.per_query(v3)[good],
                            "blend99":m.per_query(anchor)[good],
                            "candidate":m.per_query(predict(group,item,anchor,phrase))[good],
                            "v9":m.per_query(anchor+0.15*phrase)[good]})
        expected=old.loc[old.day==day].set_index("query_index").loc[frame.query_index].v9
        np.testing.assert_allclose(frame.v9,expected,rtol=0,atol=1e-14)
        output.append(frame)
    rows=pd.concat(output,ignore_index=True)
    rows.to_csv(OUT/"per_query.csv.gz",index=False,float_format="%.17g")
    doc={"choice_sha256":hashlib.sha256(spec.read_bytes()).hexdigest(),
         "days":{str(i):summarize(f) for i,f in enumerate(output)},
         "all":summarize(rows),"forward":summarize(rows[rows.day>0])}
    (OUT/"report.json").write_text(json.dumps(doc,indent=2))
    print(doc["all"],flush=True)


if __name__=="__main__":
    main()
