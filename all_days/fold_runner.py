"""Refit the frozen V2/V3 and tiny-augmented V7 releases on disjoint raw CSV splits."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

PIN = "ca9a16b422c682f3afd48068e1b46a4cf7306a47"
HERE = Path(__file__).resolve().parent
STEPS = [
    ("base", ["features.py"]), ("history", ["history.py"]),
    ("tokens", ["nn.py","tokens","--validation-day","3"]),
    *[(name,[name+".py"]) for name in ("text_features","relative","context_features","latent")],
    ("anchor_boost", ["boost.py","--mode","final","--method","softmax","--name","boost_smooth","--rounds","138","--smooth","--extras","text","history","relative","context","latent"]),
    ("anchor_nn", ["nn.py","final","--variant","regularized","--fixed-epochs","3"]),
    ("pretrained", ["v2/pretrained.py"]), ("history_context", ["v2/history_context.py"]),
    *[(tag,["-c","from v2.reproduce_v2 import candidate; candidate("+repr(tag)+",'test',True,"+repr(tag=="pctr_neural")+")"]) for tag in ("neural","vechistory","veclambda","pctr_neural","sparse")],
    ("offer_shape", ["v2/offer_shape.py"]),
    ("v2_blend", ["-c","from v3 import common as c; r=c.Rows('test'); w=c.frozen()['weights']; c.save(c.V3/'baseline_test.npy',c.ensemble.blend(c.v2_columns(r,w),w))"]),
    ("shortlist", ["v3/shortlist.py","--mode","test","--tag","family","--k","16","--rounds","85","--loss","lambda"]),
    ("v3_blend", ["-c","from v3 import common as c; import json; r=c.Rows('test'); step=next(i for i in json.loads((c.V3/'reference/state.json').read_text())['steps'] if i['name']=='shortlist' and i['accepted']); c.save(c.V3/'final_test.npy',c.mixture(r.group,r.read_path(c.V3/'baseline_test.npy'),r.read(step['candidate']),step['full_day3_share']))"]),
]

def explicit_default(folder):
    # The archived vechistory result predates persistence of the loss key.
    # This exact recipe used the trainer's softmax CLI default.
    path = folder / "v2/frozen/models/vechistory.json"
    cfg = json.loads(path.read_text())
    if "loss" not in cfg:
        cfg["loss"] = "softmax"
        path.write_text(json.dumps(cfg, indent=2))

def init(folder,source,asset):
    folder.mkdir(parents=True,exist_ok=True)
    names = subprocess.check_output(["git","-C",str(source),"ls-tree","-r","--name-only",PIN],text=True).splitlines()
    for name in names:
        path=Path(name)
        if path.suffix not in (".py",".cpp") and not (path.suffix==".json" and (name.startswith(("v2/frozen/","v3/reference/","v7/reference/")) or name=="v2/manifest.json")):
            continue
        dest=folder/path
        dest.parent.mkdir(parents=True,exist_ok=True)
        contents=subprocess.check_output(["git","-C",str(source),"show",PIN+":"+name])
        if not dest.exists() or dest.read_bytes()!=contents:
            dest.write_bytes(contents)
    for sub in ("cache","v2/models","v2/cache","results_v2",".fold_runner"):
        (folder/sub).mkdir(parents=True,exist_ok=True)
    explicit_default(folder)
    nav=folder/"v2/models/navec_hudlit.tar"
    if not nav.exists():
        nav.symlink_to(asset.resolve(strict=True))
    (folder/".fold_runner/pin").write_text(PIN)
    print("Initialized pinned sources",PIN,folder,flush=True)

def step(folder, name, args):
    mark=folder/".fold_runner"/(name+".json")
    if mark.is_file():
        print("Already completed",name,flush=True)
        return
    env=dict(os.environ)
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        env[key]="1"
    start=time.monotonic()
    print("Running",name,folder,flush=True)
    subprocess.run([sys.executable,"-u",*args],cwd=folder,env=env,check=True)
    if name in ("anchor_boost","anchor_nn"):
        src,dest=("boost_smooth","boost") if name=="anchor_boost" else ("nn_reg","nn")
        shutil.copyfile(folder/"cache"/f"pred_{src}_test.npy",folder/"cache"/f"pred_{dest}_test.npy")
    mark.write_text(json.dumps({"command":args,"seconds":round(time.monotonic()-start,2)}))
    print("Completed",name,round(time.monotonic()-start,2),flush=True)

def check_data(folder):
    import csv,gzip
    with gzip.open(folder/"data/train.csv.gz","rt") as tr,gzip.open(folder/"data/test.csv.gz","rt") as te:
        a,b=next(csv.reader(tr)),next(csv.reader(te))
        if a!=b+["target"] or a[:2]!=["search_id","item_id"]:
            raise ValueError("Expected labelled training rows and unlabelled prediction rows")

def collect(folder,dest):
    import numpy as np
    out=dest or folder/"audit_outputs"
    out.mkdir(exist_ok=True,parents=True)
    provenance=next(x for x in (folder/"provenance",folder/"split") if (x/"test_rows.npy").exists())
    paths={"rows":provenance/"test_rows.npy","v2":folder/"v3/baseline_test.npy","v3":folder/"v3/final_test.npy","tiny":folder/"v6/tiny/pred_test.npy","integrated":folder/"v7/shortlist/pred_test.npy"}
    g=np.load(folder/"cache/g_test.npy",mmap_mode="r")
    for name,src in paths.items():
        v=np.load(src,mmap_mode="r")
        if v.shape!=g.shape or not np.isfinite(v).all():
            raise ValueError(f"{name} alignment or nonfinite score")
        if name=="rows" and not np.all(v[1:]>v[:-1]):
            raise ValueError("expected ordered original physical row IDs")
        shutil.copyfile(src,out/(name+".npy"))
    split = json.loads((folder / "v6/split_audit.json").read_text())
    tiny = json.loads((folder / "v6/tiny/stats_test.json").read_text())
    diagnostics = tiny["diagnostics"]
    oof = json.loads((folder / "v7/oof/test_audit.json").read_text())
    assert oof["coverage_min"] == oof["coverage_max"] == 1
    assert split["overlap_outer_train_test_queries"] == 0
    assert all(f["held_overlap_gradient_queries"] == f["held_overlap_calibration_queries"] == 0
               for f in oof["folds"])

    report = {
        "pin": PIN,
        "work": str(folder),
        "rows": len(g),
        "queries": len(np.unique(g)),
        "train_rows": len(np.load(provenance / "train_rows.npy", mmap_mode="r")),
        "split": split,
        "recipe_normalization": "vechistory loss explicitly expands the archived trainer default softmax",
        "v3": "Seven refitted V2 components and the frozen 20% hard16 85-tree shortlist",
        "integrated": "Same V2 anchor and shortlist with 11 V6 features, training probabilities out-of-fold",
        "tiny_settings": tiny["settings"],
        "tiny_fit": {key: diagnostics[key] for key in ("fit_rows", "fit_queries", "cal_rows", "cal_queries", "cal_day")},
        "tiny_calibration": tiny["calibration"],
        "tiny_oof": {
            "assignment": oof["fold_assignment"],
            "coverage": [oof["coverage_min"], oof["coverage_max"]],
            "class_order": oof["class_order"],
            "rows": oof["rows"],
            "queries": oof["queries"],
            "train_days": oof["fit_window_days"],
            "folds": [{key: fold[key] for key in ("fold", "held_queries", "gradient_queries", "calibration_queries",
                                                   "held_overlap_gradient_queries", "held_overlap_calibration_queries")}
                      for fold in oof["folds"]],
        },
        "paths": {key: str(path) for key, path in paths.items()},
        "timings": {p.stem: json.loads(p.read_text())["seconds"] for p in (folder / ".fold_runner").glob("*.json")},
    }
    (out/"manifest.json").write_text(json.dumps(report,indent=2))
    print("Delivered",out,report["rows"],report["queries"],flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["init","v3","integrated","collect"])
    parser.add_argument("--fold-dir",type=Path,required=True)
    parser.add_argument("--source",type=Path,default=Path("/workspace/search-ranking-hackathon"))
    parser.add_argument("--asset",type=Path,default=Path("/workspace/ranking/v2/models/navec_hudlit.tar"))
    parser.add_argument("--out",type=Path)
    a=parser.parse_args(); folder=a.fold_dir.resolve()
    if a.stage=="init":
        init(folder,a.source,a.asset)
        return
    assert (folder/".fold_runner/pin").read_text()==PIN
    check_data(folder)
    if a.stage=="v3":
        for name,args in STEPS: step(folder,name,args)
    elif a.stage=="integrated":
        step(folder,"integrated",["v7/tiny_shortlist.py","test"])
    else: collect(folder,a.out)
if __name__=="__main__":
    main()
