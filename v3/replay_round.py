"""Re-run the recorded experiments in their original order on top of v2."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REFERENCE = HERE / "reference"
STAGES = ("valid", "early", "test")

def run(script, *args):
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
        env[key] = "1"
    print("+", script, *args, flush=True)
    subprocess.run([sys.executable,"-u",str(ROOT/script),*map(str,args)], cwd=ROOT, env=env, check=True)

def shortlist(stage):
    if stage == "valid":
        run("v3/shortlist.py","--mode",stage,"--tag","hard16","--k",16,"--rounds",85,"--loss","lambda")
        run("v3/shortlist.py","--mode",stage,"--tag","sampled22","--k",22,"--rounds",125,
            "--leaves",9,"--loss","sampled")
        run("v3/shortlist_select.py")
    else:
        choice = json.loads((HERE/"shortlist/family_choice.json").read_text())
        selected = next(row["variant"] for row in choice if row["fold"] is None)
        opts = ["--k",16,"--rounds",85,"--loss","lambda"] if selected=="hard16" else [
            "--k",22,"--rounds",125,"--leaves",9,"--loss","sampled"]
        run("v3/shortlist.py","--mode",stage,"--tag","family",*opts)

def build(name,stage):
    if name == "history":
        run("v3/empirical/posterior.py",stage)
        run("v3/empirical/predict.py",stage)
    elif name == "word_factor":
        run("v3/word_factor.py",stage)
    elif name == "neural_pairs":
        run("v3/neural_pairs.py",stage)
    elif name == "shortlist":
        shortlist(stage)
    elif name == "rankshape":
        if stage == "valid":
            run("v3/rank_shape.py")
    elif name == "conditional":
        if stage == "valid":
            run("v3/conditional_gate.py")
    elif name == "rubert":
        if stage != "valid":
            raise ValueError("The published RuBERT pilot provides validation predictions only.")
        run("v3/rubert_encode.py","pilot")
        run("v3/rubert_head.py")
    else:
        raise ValueError(f"No recipe for {name}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",nargs="?",default="all",choices=("all","prepare","evaluate","plan"))
    args=parser.parse_args()
    state=json.loads((REFERENCE/"state.json").read_text())
    steps=state["steps"]
    if args.stage=="plan":
        print(json.dumps([{"model":s["name"],"accepted":s["accepted"],"delta":s["delta"]["mean"]} for s in steps],indent=2))
        return
    if args.stage in ("all","prepare"):
        run("v2/reproduce_v2.py","experiment")
        run("v2/offer_shape.py")
        run("v2/offer_shape.py","--root",ROOT/"fold2")
    if args.stage=="prepare":
        return
    run("v3/common.py","baseline")
    for step in steps:
        name=step["name"]
        candidate=step["candidate"]
        build(name,"valid")
        cmd=["assess",name,"--valid",candidate["valid"],"--early",candidate["early"],"--test",candidate["test"]]
        if candidate.get("fold_valid"):
            cmd+=["--fold-valid",candidate["fold_valid"]]
        run("v3/common.py",*cmd)
        fresh=json.loads((HERE/"selection/state.json").read_text())
        if next(r["accepted"] for r in fresh["steps"] if r["name"]==name):
            for stage in ("early","test"):
                build(name,stage)
    run("v3/common.py","materialize")
    run("v3/release.py","audit")
    run("v3/release.py","export")

if __name__=="__main__":
    main()
