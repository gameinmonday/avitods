"""Reproduce the released test submission or rerun model selection on the time folds."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = HERE / "manifest.json"
FROZEN = HERE / "frozen"
OUT = ROOT / "results_v2"

# Validation caps and early stopping as used in the original comparison.
BOOST_GRID = {
    "vechistory": (370, 45),
    "veclambda": (250, 30), "shallow": (500, 55),
}

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def run(script, *args):
    env = os.environ.copy()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[name] = "1"
    print("+", script, *args, flush=True)
    subprocess.run([sys.executable, "-u", str(ROOT / script), *map(str, args)], cwd=ROOT, env=env, check=True)

def copy(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and src.samefile(dest):
        return
    shutil.copyfile(src, dest)

def frozen(relpath):
    return FROZEN / relpath

def restore(relpath):
    copy(frozen(relpath), HERE / relpath)

def recipe(entry):
    path = Path(entry["valid"])
    if path == Path("cache/pred_cat_valid.npy"):
        return "catboost"
    if path == Path("v2/sparse_valid.npy"):
        return "sparse"
    if path.parent in (Path("v2/neural"), Path("v2/pctr_neural")):
        return path.parent.name
    if path.parent == Path("v2/models") and path.name.endswith("_valid.npy"):
        return path.name.removesuffix("_valid.npy")
    raise ValueError(f'No training recipe for {entry["valid"]}')

def boost_params(tag):
    return read(frozen("models/" + tag + ".json"))

def extras_for(tag):
    if (frozen("models/" + tag + ".json")).is_file():
        return set(boost_params(tag).get("extras", []))
    return set()

def prepare_extra(tags, early):
    extras = set().union(*(extras_for(tag) for tag in tags))
    if "pretrained" in extras:
        run("v2/pretrained.py")
    for extra in ("history_context", "offer_shape"):
        if extra in extras:
            run(f"v2/{extra}.py")
            if early:
                run(f"v2/{extra}.py", "--root", ROOT / "fold2")

def frozen_anchors():
    # The published baseline fixed the grouped softmax tree at 138 trees and the
    # regularized neural net at three epochs on the day-3 tuning fold.
    run("boost.py", "--mode", "final", "--method", "softmax", "--name", "boost_smooth",
        "--rounds", 138, "--smooth", "--extras", "text", "history", "relative", "context", "latent")
    copy(ROOT/"cache/pred_boost_smooth_test.npy", ROOT/"cache/pred_boost_test.npy")
    run("nn.py", "final", "--variant", "regularized", "--fixed-epochs", 3)
    copy(ROOT/"cache/pred_nn_reg_test.npy", ROOT/"cache/pred_nn_test.npy")

def candidate(tag, stage, restore_choice, teacher_only=False):
    if tag == "catboost":
        if stage == "test":
            if restore_choice:
                copy(frozen("cat_candidate.json"), ROOT/"cache/cat_candidate.json")
            run("cat_rank.py", "--final", "--extras", "text", "history", "relative", "context", "latent")
        # v1 validation and earlier() already predict both held-out windows.
    elif tag in ("neural", "pctr_neural"):
        if restore_choice and not teacher_only:
            restore(f"{tag}/choice.json")
        program = "neural_deepset" if tag == "neural" else "pctr_text_net"
        run(f"v2/{program}.py", stage, *(["--teacher-only"] if teacher_only else []))
    elif tag == "sparse":
        if stage == "valid":
            # The full sparse experiment writes valid, early and test together.
            run("v2/sparse_rank.py")
        elif restore_choice:
            restore("sparse_choice.json")
            run("v2/sparse_rank.py", "--refit", "early" if stage == "fold2" else stage)
    else:
        cfg = boost_params(tag)
        opts = ["--mode", stage, "--tag", tag, "--extras", *cfg["extras"],
                "--loss", cfg.get("loss", "softmax"), "--leaves", cfg["leaves"], "--ridge", cfg["ridge"]]
        if cfg.get("gam"):
            opts.append("--gam")
        if stage == "valid":
            cap, patience = BOOST_GRID[tag]
            opts += ["--rounds", cap, "--patience", patience]
        else:
            rounds = cfg["rounds"] if restore_choice else read(HERE / f"models/{tag}.json")["rounds"]
            opts += ["--rounds", rounds]
        run("v2/boost_v2.py", *opts)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="submission",
                        choices=("submission","experiment","export","plan"))
    parser.add_argument("--reuse-base", action="store_true",
                        help="Use already built v1 feature blocks and v1 predictions for this stage.")
    args = parser.parse_args()
    spec = read(MANIFEST)
    choice = read(frozen("choice.json"))
    entries = spec["candidates"]
    selected = [entry for entry in entries if choice["weights"].get(entry["name"], 0) > 0]
    wanted = entries if args.stage == "experiment" else selected
    tags = list(dict.fromkeys(recipe(entry) for entry in wanted))
    if "pctr_neural" in tags and args.stage == "experiment" and "neural" not in tags:
        tags.insert(0,"neural")  # pCTR validation compares against the DeepSets prediction.
    if "neural" in tags and "pctr_neural" in tags:
        tags.remove("neural")
        tags.insert(0,"neural")
    if args.stage == "plan":
        print(json.dumps({"weights":choice["weights"], "submission_recipes":tags,
                          "experiment_recipes":list(dict.fromkeys(recipe(e) for e in entries))},
                         indent=2,ensure_ascii=False))
        return
    OUT.mkdir(exist_ok=True)
    if args.stage == "export":
        copy(frozen("choice.json"), OUT/"choice.json")
        run("v2/ensemble.py","export",MANIFEST)
        return
    full = args.stage == "experiment"
    if not args.reuse_base:
        run("reproduce.py","prepare")
        if full:
            for stage in ("validate","fit","earlier"):
                run("reproduce.py",stage)
        else:
            frozen_anchors()
    prepare_extra(tags, early=full)
    if full:
        for tag in tags:
            candidate(tag,"valid",False)
        run("v2/ensemble.py","choose",MANIFEST)
        weights = read(OUT/"choice.json")["weights"]
        for tag in tags:
            candidate(tag,"fold2",False)
        needed = [e for e in entries if weights.get(e["name"], 0)>0]
        for tag in dict.fromkeys(recipe(e) for e in needed):
            teacher_only = tag == "pctr_neural" and not any("pctr_neural/pred_" in e["test"] for e in needed)
            candidate(tag,"test",False,teacher_only)
        run("v2/ensemble.py","audit",MANIFEST)
    else:
        for tag in tags:
            teacher_only = tag == "pctr_neural" and not any("pctr_neural/pred_" in e["test"] for e in selected)
            candidate(tag,"test",True,teacher_only)
        copy(frozen("choice.json"),OUT/"choice.json")
    run("v2/ensemble.py","export",MANIFEST)

if __name__ == "__main__":
    main()
