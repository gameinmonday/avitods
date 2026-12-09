"""Recalculate the seven round-four candidates and perform the frozen comparison."""
import argparse
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from prepare_v3 import run

def candidate(name):
    if name=="rank_svm":run("v4/linear_rank.py","valid")
    elif name=="knn":run("v4/knn/retrieval.py","valid")
    elif name=="xgb":
        for variant in ("ndcg","pairwise"):
            run("v4/xgb_rank.py","--variant",variant,"--threads",1)
        run("v4/xgb_select.py","select")
    elif name=="cat_pairlogit":run("v4/cat_pairlogit.py","valid")
    elif name=="siamese":run("v4/metric_learning.py","valid")
    elif name=="swap_gain":run("v4/swap_gain.py","validate")
    elif name=="buyer_repeat":run("v4/buyer_repeat.py")
    else:raise ValueError(f"No training recipe for {name}")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",nargs="?",default="all",choices=("all","prepare","evaluate","plan"))
    parser.add_argument("--reuse-v2",action="store_true",help="Use the complete prior v2 experiment outputs when preparing v3.")
    args=parser.parse_args()
    reference=json.loads((HERE/"reference/state.json").read_text())
    if args.stage=="plan":
        print(json.dumps(reference["order"],indent=2))
        return
    if args.stage in ("prepare","all"):
        run("v4/prepare_v3.py",*(["--reuse-v2"] if args.reuse_v2 else []))
    if args.stage=="prepare":return
    run("v4/gate.py","init")
    for step in reference["steps"]:
        name=step["name"]
        candidate(name)
        entry=step["candidate"]
        cmd=["assess",name]
        for key in ("valid","early","test"):
            cmd+=["--"+key,entry[key]]
        if entry.get("fold_valid"):
            cmd+=["--fold-valid",entry["fold_valid"]]
        run("v4/gate.py",*cmd)
    run("v4/gate.py","freeze")
    state=json.loads((HERE/"selection/state.json").read_text())
    if any(s["accepted"] for s in state["steps"]):
        raise RuntimeError("The new run selected a candidate; inspect its fold metrics before producing a different release.")
    run("v4/gate.py","materialize")
    run("v4/verify_v3.py")

if __name__=="__main__":
    main()
