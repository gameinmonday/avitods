"""Rebuild v3 validation, matched folds and test scores using its published choices."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from v3 import common
from v3.shortlist import rerank

def run(script,*args):
    env=os.environ.copy()
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
        env[key]="1"
    print("+",script,*args,flush=True)
    subprocess.run([sys.executable,"-u",str(ROOT/script),*map(str,args)],cwd=ROOT,env=env,check=True)

def rebuild_folds():
    folder=ROOT/"v3/shortlist"
    output=ROOT/"v3/selection/shortlist"
    output.mkdir(exist_ok=True,parents=True)
    d3=common.Rows("d3")
    metric,eligible,fold=common.d3_metric(d3)
    raw=np.load(folder/"family_raw_valid.npy",mmap_mode="r")[d3.score_idx]
    selected=np.flatnonzero(np.isfinite(raw))
    assessment=json.loads((ROOT/"v3/reference/selection/shortlist/assessment.json").read_text())
    reference=json.loads((ROOT/"v3/reference/state.json").read_text())
    shortlist=next(step for step in reference["steps"] if step["name"]=="shortlist")
    if [step["name"] for step in reference["steps"] if step["accepted"]]!=["shortlist"]:
        raise ValueError("This runner expects the frozen top-16 v3 solution.")
    chosen=json.loads((ROOT/"v3/reference/shortlist/family_choice.json").read_text())
    if any(entry["variant"]!="hard16" for entry in chosen):
        raise ValueError("The published fold recipes have changed.")
    oof=np.empty(int(eligible.sum()),np.float64)
    for entry in assessment["folds"]:
        j=entry["fold"]
        baseline=np.load(ROOT/f"v3/selection/baseline_fold{j}.npy",mmap_mode="r")
        candidate=rerank(baseline,raw[selected],selected,d3.group)
        score=common.mixture(d3.group,baseline,candidate,entry["share"])
        common.save(output/f"inc_fold{j}.npy",score)
        mask=fold==j
        oof[mask]=metric.per_query(score)[eligible][mask]
    pd.DataFrame({"query_index":metric.group_ids[eligible],"fold":fold,"candidate":oof}).to_csv(
        output/"day3_oof.csv.gz",index=False,float_format="%.17g")
    state=ROOT/"v3/selection/state.json"
    frozen=ROOT/"v3/reference/state.json"
    if state.exists() and json.loads(state.read_text())!=reference:
        raise ValueError("This checkout already contains a different v3 selection.")
    shutil.copyfile(frozen,state)
    common.materialize()
    common.save(output/"inc_d3.npy",d3.read_path("v3/final_valid.npy"))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-v2",action="store_true",help="Use completed v2 experiment caches and predictions.")
    args=parser.parse_args()
    if not args.reuse_v2:
        run("v2/reproduce_v2.py","experiment")
    for root in (ROOT,ROOT/"fold2"):
        run("v2/offer_shape.py","--root",root)
    run("v3/common.py","baseline")
    for mode in ("valid","early","test"):
        run("v3/shortlist.py","--mode",mode,"--tag","family","--k",16,"--rounds",85,"--loss","lambda")
    rebuild_folds()
    for stage in ("audit","export"):
        run("v3/release.py",stage)

if __name__=="__main__":
    main()
