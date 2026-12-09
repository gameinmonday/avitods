"""Reproduce the fifth-round comparison from the published v3 ranking pipeline."""
import argparse
import json
from pathlib import Path
import sys

ROUND = Path(__file__).resolve().parent
sys.path.insert(0, str(ROUND.parent))
from v4.prepare_v3 import run

SCRIPTS = {
    "calibrated_gain": "v5/gain.py",
    "market_price": "v5/market/market.py",
    "lexical_intent": "v5/intent/intent_rank.py",
    "honest_forest": "v5/honest_forest.py",
    "tail_challenger": "v5/tail_challenger.py",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=("all", "prepare", "evaluate", "plan"))
    parser.add_argument("--reuse-v2", action="store_true", help="Use existing v2 training, validation and test caches when rebuilding v3.")
    args = parser.parse_args()
    reference = json.loads((ROUND / "reference/state.json").read_text())
    if args.stage == "plan":
        print(json.dumps(reference["order"], indent=2))
        return
    if args.stage in ("prepare", "all"):
        run("v4/prepare_v3.py", *(["--reuse-v2"] if args.reuse_v2 else []))
    if args.stage == "prepare":
        return

    run("v5/gate.py", "init")
    for step in reference["steps"]:
        name = step["name"]
        if name == "lexical_intent":
            run("v5/intent/intent_features.py")
        run(SCRIPTS[name], "valid")
        entry = step["candidate"]
        flags = []
        for field in ("valid", "early", "test"):
            flags.extend(["--" + field, entry[field]])
        if entry["fold_valid"]:
            flags.extend(["--fold-valid", entry["fold_valid"]])
        run("v5/gate.py", "assess", name, *flags)
        state = json.loads((ROUND / "selection/state.json").read_text())
        if next(r["accepted"] for r in state["steps"] if r["name"] == name):
            for phase in ("early", "test"):
                run(SCRIPTS[name], phase)

    for stage in ("freeze", "materialize", "release"):
        run("v5/gate.py", stage)
    run("v5/diagnose.py")


if __name__ == "__main__":
    main()
