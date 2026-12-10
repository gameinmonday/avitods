"""Independently verify shortlist preservation and count ranking changes from V12."""
import json
import os
from pathlib import Path
import sys
for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import group_starts
from v12.text_margin import predict
from v9.pctr_gate import make_predictors,references

OUT=ROOT/"results_v15/boost"

def check(day):
    test=day=="test"
    part="test" if test else "train"
    g,it,_,v3,tiny,pctr,_=references(day)
    mask=slice(None) if test else np.load(ROOT/"cache/day_train.npy",mmap_mode="r")==day
    phrase=np.load(ROOT/f"results_v9/text/phrase_{part}.npy",mmap_mode="r")[mask]
    old=predict(g,it,make_predictors(g,v3,tiny,pctr)[0],phrase)
    new=np.load(OUT/f"pred_{day if test else 'day'+str(day)}.npy",mmap_mode="r")
    assert old.shape==new.shape and np.isfinite(new).all()
    starts=group_starts(g)
    sizes=np.diff(np.r_[starts,len(g)])
    before=np.lexsort((it,-old,g)); after=np.lexsort((it,-new,g))
    r=np.arange(len(g))-np.repeat(starts,sizes)
    assert np.array_equal(np.sort(before[r<12]),np.sort(after[r<12]))
    assert np.array_equal(old[before[r>=12]],new[before[r>=12]])
    assert np.array_equal(before[r>=12],after[r>=12])
    return {"rows":len(new),"queries":len(starts),"changes_top1":int((before[starts]!=after[starts]).sum()),
            "changes_top10_order":int(np.logical_or.reduceat((r<10)&(before!=after),starts).sum()),
            "changed_candidate_scores":int((old!=new).sum()),"unchanged_outside_top12":True}

if __name__=="__main__":
    report={str(d):check(d) for d in [0,1,2,3,4,"test"]}
    (OUT/"support_check.json").write_text(json.dumps(report,indent=2))
    print(report["test"])
