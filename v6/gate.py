"""V6 single-candidate assessment and release, based on the frozen V3 champion."""
import argparse
import fcntl
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from v3.common import Rows, mixture, save
from v4 import gate as engine
from v6 import diagnostics

V6=ROOT/"v6"
NAME="tiny_decision"


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="stage",required=True)
    for name in ("init","freeze","materialize","release"): sub.add_parser(name)
    a=sub.add_parser("assess")
    for field in ("valid","early","test"):
        a.add_argument("--"+field,default=f"v6/tiny/pred_{field}.npy")
    a.add_argument("--fold-valid",help="fold-specific full-day3 or full-validation array containing {fold}")
    a.add_argument("--probabilities",default="v6/tiny/probs_valid.npy",help="P0,P1,P3 matrix in full validation order")
    args=p.parse_args()
    engine.OUT=V6/"selection"
    engine.POLICY="v6-matched-query-cv"
    engine.BATCH=(NAME,)
    engine.EXTRA=()
    engine.OUT.mkdir(parents=True,exist_ok=True)
    with (engine.OUT/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        engine.initialize()
        state=engine.read_json(engine.OUT/"state.json")
        if state["order"]!=[NAME]:
            raise ValueError("unexpected V6 candidate order")
        if args.stage=="assess":
            candidate=engine.Candidate(NAME,args.valid,args.early,args.test,args.fold_valid)
            if state["steps"]:
                old=engine.read_json(engine.OUT/NAME/"standalone.json")
                if (old["score_file_sha256"]!=engine.sha(ROOT/args.valid)
                    or old["probabilities"]["file_sha256"]!=engine.sha(ROOT/args.probabilities)):
                    raise ValueError("the scored checkpoint no longer matches the recorded V6 assessment")
            report=diagnostics.assess(candidate,args.probabilities)
            print("Standalone day-3 NDCG",report["ndcg"],flush=True)
            engine.assess(candidate,state)
        elif args.stage=="freeze":
            engine.freeze(state)
        elif args.stage=="materialize":
            if not state["frozen"]: raise ValueError("freeze before materializing predictions")
            for part in ("valid","early","test"):
                rows=Rows(part)
                pred=rows.read_path(str(engine.V3/f"final_{part}.npy"))
                for item in state["steps"]:
                    if item["accepted"]:
                        candidate=engine.Candidate(**item["candidate"])
                        pred=mixture(rows.group,pred,candidate.scores(rows),item["full_day3_share"])
                save(V6/f"final_{part}.npy",pred)
        elif args.stage=="release":
            from v6.release import release
            release(state)


if __name__=="__main__":
    main()
