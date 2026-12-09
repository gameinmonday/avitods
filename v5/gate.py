"""Run V5 experiments with the previous matched query-level validation protocol."""
import argparse
import fcntl
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from v4 import gate as engine
from v3.common import Rows, mixture, save

V5 = ROOT/"v5"
ORDER = ("calibrated_gain", "market_price", "lexical_intent", "honest_forest", "tail_challenger")


def configure_engine() -> None:
    """Set the inputs and output directory of the existing gate for this CLI process."""
    engine.OUT = V5/"selection"
    engine.POLICY = "v5-matched-query-cv"
    engine.BATCH = ORDER
    engine.EXTRA = ()


def materialize(state: dict) -> None:
    if not state["frozen"]:
        raise ValueError("materialization requires frozen selection")
    accepted = [item for item in state["steps"] if item["accepted"]]
    for split in ("valid", "early", "test"):
        rows=Rows(split)
        pred=rows.read_path(str(engine.V3/f"final_{split}.npy"))
        for step in accepted:
            candidate=engine.Candidate(**step["candidate"])
            pred=mixture(rows.group,pred,candidate.scores(rows),step["full_day3_share"])
        save(V5/f"final_{split}.npy",pred)
    print("V5 final scores materialized.", flush=True)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="stage",required=True)
    for name in ("init","freeze","materialize","release"):
        sub.add_parser(name)
    assess=sub.add_parser("assess")
    assess.add_argument("name",choices=ORDER)
    for field in ("valid","test","early"):
        assess.add_argument("--"+field,required=True)
    assess.add_argument("--fold-valid",help="fold-specific day-3 or full validation files with {fold}")
    args=parser.parse_args()
    configure_engine()
    engine.OUT.mkdir(parents=True,exist_ok=True)
    with (engine.OUT/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        engine.initialize()
        state=engine.read_json(engine.OUT/"state.json")
        if state["order"] != list(ORDER):
            raise ValueError("candidate order differs from frozen experimental design")
        if args.stage=="assess":
            candidate=engine.Candidate(args.name,args.valid,args.early,args.test,args.fold_valid)
            engine.assess(candidate,state)
        elif args.stage=="freeze":
            engine.freeze(state)
        elif args.stage=="materialize":
            materialize(state)
        elif args.stage=="release":
            from v5.release import release
            release(state)


if __name__=="__main__":
    main()
