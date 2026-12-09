"""Rebuild the frozen test ranking from the seven v2 models and top-16 reranker."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import common
from release import export_files

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REF=HERE/"reference"

def run(script,*args):
    print("+",script,*args,flush=True)
    env=os.environ.copy()
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
        env[key]="1"
    subprocess.run([sys.executable,"-u",str(ROOT/script),*map(str,args)],cwd=ROOT,env=env,check=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    flags=parser.add_mutually_exclusive_group()
    flags.add_argument("--reuse-v2",action="store_true",help="Use existing v2 feature and test prediction arrays.")
    flags.add_argument("--reuse-components",action="store_true",help="Use existing v2 and shortlist test predictions.")
    parser.add_argument("--out",type=Path,default=ROOT/"results_v3")
    args=parser.parse_args()
    state=json.loads((REF/"state.json").read_text())
    choice=common.frozen()
    if state["frozen_v2_hash"]!=choice["manifest_hash"]:
        raise ValueError("This selection belongs to a different baseline.")
    if not (args.reuse_v2 or args.reuse_components):
        run("v2/reproduce_v2.py","submission")
    rows=common.Rows("test")
    baseline=common.ensemble.blend(common.v2_columns(rows,choice["weights"]),choice["weights"])
    common.save(HERE/"baseline_test.npy",baseline)
    score=baseline
    kept=[]
    for step in state["steps"]:
        if not step["accepted"]:
            continue
        if step["name"]!="shortlist":
            raise ValueError("Unsupported frozen component: "+step["name"])
        if not args.reuse_components:
            run("v2/offer_shape.py")
            cfg=json.loads((REF/"shortlist/family_choice.json").read_text())
            full=next(entry for entry in cfg if entry["fold"] is None)
            if full["variant"]!="hard16":
                raise ValueError("Unsupported frozen shortlist model.")
            run("v3/shortlist.py","--mode","test","--tag","family","--k",16,"--rounds",85,"--loss","lambda")
        score=common.mixture(rows.group,score,rows.read(step["candidate"]),step["full_day3_share"])
        kept.append(step["name"])
    common.save(HERE/"final_test.npy",score)
    old_export=json.loads((ROOT/"v2/frozen/export.json").read_text())
    report=export_files(ROOT/"data",args.out,score,baseline,kept,choice["manifest_hash"],old_export["packed_sha256"])
    print(json.dumps(report,indent=2),flush=True)

if __name__=="__main__":
    main()
