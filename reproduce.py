"""Reproduce the search ranking comparison and the official packed submission."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
EXTRAS = ["text", "history", "relative", "context", "latent"]


def run(script, *args, root=ROOT):
    env = os.environ.copy()
    for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"]:
        env[key] = "1"
    command = [sys.executable, "-u", str(root / script), *map(str, args)]
    print("+", Path(command[2]).name, *command[3:], flush=True)
    subprocess.run(command, cwd=root, env=env, check=True)


def ensure_inputs():
    required = ("train.csv.gz", "test.csv.gz", "sample_submission.csv", "pack_submission.py")
    if any(not (ROOT / "data" / name).is_file() for name in required):
        run("fetch.py")


def prepare():
    ensure_inputs()
    run("evaluate.py")
    run("features.py")
    run("history.py")
    prepare_text(ROOT, 3)


def prepare_text(root, validation_day):
    run("nn.py", "tokens", "--root", root, "--validation-day", validation_day)
    for script in ("text_features.py", "relative.py", "context_features.py", "latent.py"):
        run(script, root=root)


def neural_alias(root, stage):
    cache = root / "cache"
    source = cache / f"pred_nn_reg_{stage}.npy"
    destination = cache / f"pred_nn_{stage}.npy"
    # An existing output may be hard-linked to the source from a previous run.
    if not destination.exists() or not source.samefile(destination):
        shutil.copyfile(source, destination)


def validate():
    for name, method, patience, options in [
        ("boost_smooth", "softmax", 45, ["--smooth"]),
        ("boost_softfull", "softmax", 42, []),
        ("boost_cefull", "xentropy", 42, []),
    ]:
        run("boost.py", "--method", method, "--name", name, "--patience", patience,
            "--extras", *EXTRAS, *options)
    run("boost_select.py")
    run("cat_rank.py", "--extras", *EXTRAS)
    run("nn.py", "validate", "--variant", "regularized")
    neural_alias(ROOT, "valid")
    run("finish.py", "choose")


def fit():
    selection = json.loads((ROOT / "results" / "choice.json").read_text())
    w = selection["submitted_neural_weight"]
    cat_weight = selection["cat_weight_in_trees"]
    if w < 1 and cat_weight < 1:
        run("boost_select.py", "--final")
    if w < 1 and cat_weight > 0:
        run("cat_rank.py", "--final", "--extras", *EXTRAS)
    if w > 0:
        run("nn.py", "final", "--variant", "regularized", "--fixed-epochs", 3)
        neural_alias(ROOT, "test")


def earlier():
    """Train fresh models on days 0–1 to predict day 2 with frozen settings."""
    run("earlier_fold.py")
    fold = ROOT / "fold2"
    for filename in ("text_features.py", "text_kernel.cpp", "latent.py", "latent_kernel.cpp",
                     "relative.py", "context_features.py", "context_features.cpp", "evaluate.py",
                     "boost.py", "boost_select.py", "cat_rank.py"):
        shutil.copyfile(ROOT / filename, fold / filename)
    prepare_text(fold, 2)
    selected = json.loads((ROOT / "cache" / "boost_choice.json").read_text())["models"]
    filenames = ["boost_choice.json", "cat_candidate.json", *(n + "_params.json" for n in selected)]
    for filename in filenames:
        shutil.copyfile(ROOT / "cache" / filename, fold / "cache" / filename)
    run("boost_select.py", "--final", root=fold)
    run("cat_rank.py", "--final", "--extras", *EXTRAS, root=fold)
    run("nn.py", "final", "--variant", "regularized", "--fixed-epochs", 3, "--root", fold)
    neural_alias(fold, "test")
    run("finish.py", "earlier")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all",
                        choices=["all", "fetch", "prepare", "validate", "fit", "export", "earlier"],
                        help="all runs prepare, validate, fit, export; earlier is optional")
    stage = parser.parse_args().stage
    if stage == "all":
        prepare()
        validate()
        fit()
        run("finish.py", "export")
    elif stage == "fetch":
        run("fetch.py")
    elif stage == "export":
        run("finish.py", "export")
    elif stage == "prepare":
        prepare()
    elif stage == "validate":
        validate()
    elif stage == "fit":
        fit()
    else:
        earlier()


if __name__ == "__main__":
    main()
