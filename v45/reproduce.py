"""Build the V45, V59, V67, V79, V81, V102, V109, V118, V142, V146, V150, V161, V171, V178, V183, V201, V206, V209, V222 or V225 submission from original CSVs and frozen release recipes.

Examples (from the released repository):
  python -m v45.reproduce --version 225 --data-dir data --work-dir ../v225-clean
  python -m v45.reproduce --version 222 --data-dir data --work-dir ../v222-clean
  python -m v45.reproduce --version 209 --data-dir data --work-dir ../v209-clean
  python -m v45.reproduce --version 206 --data-dir data --work-dir ../v206-clean
  python -m v45.reproduce --version 201 --data-dir data --work-dir ../v201-clean
  python -m v45.reproduce --version 183 --data-dir data --work-dir ../v183-clean
  python -m v45.reproduce --version 178 --data-dir data --work-dir ../v178-clean
  python -m v45.reproduce --version 171 --data-dir data --work-dir ../v171-clean
  python -m v45.reproduce --version 161 --data-dir data --work-dir ../v161-clean
  python -m v45.reproduce --version 150 --data-dir data --work-dir ../v150-clean
  python -m v45.reproduce --version 146 --data-dir data --work-dir ../v146-clean
  python -m v45.reproduce --version 142 --data-dir data --work-dir ../v142-clean
  python -m v45.reproduce --version 118 --data-dir data --work-dir ../v118-clean
  python -m v45.reproduce --version 109 --data-dir data --work-dir ../v109-clean
  python -m v45.reproduce --version 102 --data-dir data --work-dir ../v102-clean
  python -m v45.reproduce --version 81 --data-dir data --work-dir ../v81-clean
  python -m v45.reproduce --version 79 --data-dir data --work-dir ../v79-clean
  python -m v45.reproduce --version 67 --data-dir data --work-dir ../v67-clean
  python -m v45.reproduce --version 59 --data-dir data --work-dir ../v59-clean
  python -m v45.reproduce --version 59 --audit-tiny --data-dir data --work-dir ../v59-audit
  python -m v45.reproduce --plan
  python -m v45.reproduce --data-dir data --work-dir ../v45-clean
  python -m v45.reproduce --reuse-components ../v45-clean --data-dir data --work-dir ../v45-replay

A new working directory isolates every stage. Its version-specific result directory holds
the CSV, CSV.GZ, official TXT and verified hashes. Raw inputs are linked read-only
by convention; the underlying production scripts read them, never update them.
"""
import argparse
import hashlib
from importlib import metadata, util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
NAMES=("train.csv.gz","test.csv.gz","sample_submission.csv","pack_submission.py")
def production(audit):
    commands=[("v3/submit.py",)]
    tiny=("-m","v6.predict_release")
    if audit:
        commands.append(("v6/tiny.py","run","--stage","test","--train","data/train.csv.gz",
                         "--test","data/test.csv.gz","--out","v6/retrained","--threads","2"))
        tiny+=("--compare","v6/retrained")
    return commands+[tiny,("v9/text_features.py","test")]
VERSIONS={"numpy":"2.3.5","pandas":"2.2.3","scipy":"1.17.0","scikit-learn":"1.8.0","lightgbm":"4.6.0","torch":"2.15.0+cpu"}
FRESH_VERSIONS={"navec":"0.10.0","pymorphy3":"2.0.6","pymorphy3-dicts-ru":"2.4.417150.4580142"}
REFERENCE="v45/reference/catalog/catalog/export.json"
INPUT_RECEIPT="v45/reference/replay.json"
FROZEN=[
    "v2/frozen/choice.json","v2/frozen/export.json","v3/reference/state.json",
    "v22/reference/neural/production.pt","v24/reference/transport/full.json",
    "v27/reference/domain/report.json",*(f"v27/reference/domain/classifier_{i}.txt" for i in range(5)),
    "v31/reference/intent/design.json","v41/reference/title/choice.json","v45/reference/catalog/choice.json",
    INPUT_RECEIPT,REFERENCE,
]
NAVEC_SHA="0a89ec8198d0ae9ee3bbb31bbf2c0115bf033e56a337b74d6ca1fe5623165446"

def sha(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()

def versions(reuse):
    expected={**VERSIONS,**({} if reuse else FRESH_VERSIONS)}
    info={}
    for name,ref in expected.items():
        try:current=metadata.version(name)
        except metadata.PackageNotFoundError:current=None
        info[name]={"installed":current,"reference":ref}
    return info

def component_paths(src):
    receipt=src/INPUT_RECEIPT
    if not receipt.is_file():return []
    paths=json.loads(receipt.read_text())["input_files"]
    # The three official CSVs come from --data-dir, the official packer can be
    # taken from that directory or the repository. Everything else is an input.
    return [Path(p) for p in paths if not p.startswith("data/")]

def stage_sources(src,dst):
    # Copy versioned implementation/recipe files rather than symlinking scripts:
    # each historical producer uses Path(__file__).resolve() to find its data.
    # No previous predictions, native kernels, feature caches or result directories.
    def copy(p):
        target=dst/p.relative_to(src)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,target)
    for pattern in ("*.py","*.cpp","*.h","requirements.txt"):
        for p in src.glob(pattern):copy(p)
    for directory in sorted(src.glob("v[0-9]*")):
        if not directory.is_dir() or not directory.name[1:].isdigit():continue
        for pattern in ("*.py","*.cpp","*.h","*recipe.json","*spec.json","manifest.json"):
            for p in directory.glob(pattern):copy(p)
        for d in (directory/"reference",directory/"frozen"):
            if d.is_dir():
                for p in sorted(d.rglob("*")):
                    if p.is_file() and p.suffix in (".json",".txt",".pt"):copy(p)

def link(src,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.symlink_to(src.resolve(strict=True))

def render(cmd):
    return "python "+" ".join(cmd)

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version",choices=["45","59","67","79","81","102","109","118","142","146","150","161","171","178","183","201","206","209","222","225"],default="45",help="Submission recipe to build (default 45).")
    ap.add_argument("--audit-tiny",action="store_true",help="Also train V6 from scratch and compare forecasts. Export still uses the original V6 checkpoint.")
    ap.add_argument("--source",type=Path,default=ROOT,help="Release Git checkout or extracted release source including v45/reference.")
    ap.add_argument("--data-dir",type=Path,help="Directory with the three original competition inputs. Default: SOURCE/data.")
    ap.add_argument("--work-dir",type=Path,help="New or empty persistent directory; default: a new version-specific build under the current directory.")
    ap.add_argument("--reuse-components",nargs="?",const="",metavar="DIR",help="Explicitly use previously built V3/V6/phrase arrays and text/tabular feature blocks from DIR (default SOURCE). No model training.")
    ap.add_argument("--navec",type=Path,help="Optional local original Navec tar, SHA-256 checked; otherwise the original trainer downloads its pinned public model.")
    ap.add_argument("--plan",action="store_true",help="Display commands, available data, release assets and dependency versions without creating files.")
    args=ap.parse_args()
    src=args.source.resolve();data=(args.data_dir or (src/"data")).resolve()
    reuse=args.reuse_components is not None
    cache=Path(args.reuse_components or src).resolve() if reuse else None
    raw={name:data/name for name in NAMES}
    if not raw["pack_submission.py"].is_file():raw["pack_submission.py"]=src/"data/pack_submission.py"
    components=component_paths(src)
    missing=[str(path) for path in raw.values() if not path.is_file()]
    number=int(args.version)
    release="v"+args.version
    outputs={"v45":"catalog/catalog","v59":"rediscovery/affordable","v67":"vote/mean_cutoff","v79":"price_anchor/recent_budget","v81":"window/two_days","v102":"burst/different","v109":"decision/veto","v118":"decision/intermittent","v142":"decision/purpose","v146":"decision/separate","v150":"decision/both","v161":"decision/repeated","v171":"decision/specific","v178":"decision/veto","v183":"decision/expensive","v201":"decision/follow","v206":"decision/middle","v209":"decision/joint","v222":"decision/six","v225":"decision/memory"}
    reference=release+"/reference/"+outputs[release]+"/export.json"
    extra=["v58/reference/reach/choice.json","v59/reference/rediscovery/choice.json",reference] if number>=59 else []
    if number>=67:
        extra.extend(["v67/reference/vote/choice.json","v67/reference/vote/seed67031.pt","v67/reference/vote/seed67049.pt"])
    if number>=79:extra.append("v79/reference/price_anchor/choice.json")
    if number>=81:extra.append("v81/reference/window/choice.json")
    if number>=102:extra.append("v102/reference/burst/choice.json")
    if number>=109:extra.extend(["v109/reference/combined/test.pt","v109/reference/combined/test.json","v109/reference/decision/choice.json"])
    if number>=118:extra.extend(["v118/reference/decision/choice.json",*(f"v118/reference/chain/coverage_test{d}.json" for d in range(8,13))])
    if number>=225:extra.extend(["v222/reference/decision/six/export.json","v225/reference/decision/choice.json"])
    if number>=222:
        extra.extend(["v209/reference/decision/joint/export.json","v219/reference/test/review.json","v222/reference/decision/choice.json"])
        for seed in [203101,203102,203103,216101,216102,216103,216104]:
            extra.extend([f"v216/reference/learn/{seed}_5.json",f"v222/reference/weights/{seed}.pt"])
    if number>=209:extra.extend(["v209/reference/decision/choice.json","v209/reference/learn/weights.json"])
    if number>=206:extra.extend(["v206/reference/decision/choice.json","v201/reference/decision/follow/export.json"])
    if number>=201:extra.extend(["v201/reference/decision/choice.json","v183/reference/decision/expensive/export.json"])
    if number>=183:extra.extend(["v183/reference/decision/choice.json","v178/reference/decision/veto/export.json"])
    if number>=178:extra.extend(["v178/reference/decision/choice.json","v171/reference/decision/specific/export.json"])
    if number>=171:extra.extend(["v171/reference/decision/choice.json","v168/reference/learn/weights.json","v161/reference/decision/repeated/export.json"])
    if number>=161:extra.extend(["v161/reference/decision/choice.json","v150/reference/decision/both/export.json"])
    if number>=150:extra.extend(["v150/reference/decision/choice.json","v146/reference/decision/separate/export.json"])
    if number>=146:extra.extend(["v146/reference/decision/choice.json","v146/reference/calibration/fit_test.json","v142/reference/decision/purpose/export.json","v142/reference/decision/vs_v118.json"])
    if number>=142:extra.extend(["v142/reference/decision/choice.json","v118/reference/decision/intermittent/export.json","v140/reference/preposition/coverage_test.json"])
    if not reuse:extra.append("v6/reference/tiny.pt")
    if args.audit_tiny and reuse:ap.error("--audit-tiny requires the full build mode")
    missing.extend(str(src/name) for name in FROZEN+extra if not (src/name).is_file())
    if cache is not None:missing.extend(str(cache/name) for name in components if not (cache/name).is_file())
    if args.navec and (reuse or not args.navec.is_file()):
        ap.error("--navec requires a local file and the full (training) mode")
    pkgs=versions(reuse)
    if number>=142 and reuse:pkgs.update({k:v for k,v in versions(False).items() if k.startswith("pymorphy3")})
    commands=(production(args.audit_tiny) if not reuse else [])+[("-m",release+".export")]
    plan={"mode":"reuse explicit components" if reuse else "train V3, use published V6 weights, build V9 phrase features",
          "commands":list(map(render,commands)),"reference_python":"3.12","current_python":sys.version.split()[0],
          "packages":pkgs,"g++":shutil.which("g++"),"missing_files":missing,
          "frozen_upper_layers":["V6 tiny.pt","V22 production.pt","V24 fitted coefficients","V27 five routing classifiers"]+(["V67 two additional V6 networks"] if number>=67 else []),
          "components_source":str(cache) if reuse else None,
          "destination":str(args.work_dir.resolve()) if args.work_dir else "a new persistent version-specific build directory",
          "external_asset":None if reuse else str(args.navec or "Navec archive via original SHA-256-verified downloader"),
          "component_paths":[str(p) for p in components]}
    if number>=109:plan["frozen_upper_layers"].append("V109 conditional normalized gain network")
    if number>=118:plan["frozen_upper_layers"].append("V118 two earlier slates, no new weights")
    if number>=225:plan["frozen_upper_layers"].append("V223 price per gigabyte after the V222 vote")
    if number>=222:plan["frozen_upper_layers"].append("V219 graph and seven V216 attention models with a six-vote rule")
    if number>=209:plan["frozen_upper_layers"].append("V209 directed co-posting proxy with frozen logistic weights before price-side competition")
    if number>=206:plan["frozen_upper_layers"].append("V206 price-side competition on ranks 4 through 10")
    if number>=201:plan["frozen_upper_layers"].append("V201 view ordering and within-ten title comparison")
    if number>=183:plan["frozen_upper_layers"].append("V183 discount for duplicate long titles at common or above-minimum prices")
    if number>=178:plan["frozen_upper_layers"].append("V178 winner preservation and V6 membership vote")
    if number>=171:plan["frozen_upper_layers"].append("V171 contrast of learned pair affinity against control items")
    if number>=161:plan["frozen_upper_layers"].append("V161 prior views on already old listings")
    if number>=150:plan["frozen_upper_layers"].append("V150 rental offers and uninflected model compatibility")
    if number>=146:plan["frozen_upper_layers"].append("V146 regularized coefficients for preposition effects")
    if number>=142:plan["frozen_upper_layers"].append("V142 preposition, case and intended use")
    print(json.dumps(plan,indent=2,ensure_ascii=False),flush=True)
    if args.plan:return
    errors=[]
    if missing:errors.append("Required input or release file is missing; see missing_files.")
    if any(v["installed"] is None for v in pkgs.values()):errors.append("Install the missing production packages printed above in this interpreter.")
    if (not reuse or number>=209) and not plan["g++"]:errors.append("g++ with C++17 is required to build native text features.")
    if sys.version_info[:2]<(3,11):errors.append("Python >=3.11 is required; the release used 3.12.")
    if args.navec and sha(args.navec)!=NAVEC_SHA:errors.append("Wrong original Navec archive SHA-256.")
    if errors:ap.exit(2,"\n".join(errors)+"\n")
    if args.work_dir:
        dst=args.work_dir.resolve()
        if dst.exists() and (not dst.is_dir() or any(dst.iterdir())):ap.error("--work-dir must be new or empty")
        dst.mkdir(parents=True,exist_ok=True)
    else:dst=Path(tempfile.mkdtemp(prefix=release+"-build-",dir=Path.cwd()))
    print("Build directory:",dst,flush=True)
    stage_sources(src,dst)
    for name,p in raw.items():link(p,dst/"data"/name)
    if reuse:
        for name in components:link(cache/name,dst/name)
    elif args.navec:link(args.navec,dst/"v2/models/navec_hudlit.tar")
    env=os.environ.copy()
    # Child scripts use both script-relative and package imports. No dependency
    # can accidentally come from the invoking checkout or its PYTHONPATH.
    env["PYTHONPATH"]=str(dst)
    if number>=222:env["AVITO_TEXT_CACHE"]=str(dst/"results_v222"/"tokens")
    env.update({k:"1" for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS")})
    for cmd in commands:
        print("+",render(cmd),flush=True)
        subprocess.run([sys.executable,"-u",*cmd],cwd=dst,env=env,check=True)
    out=dst/("results_"+release)/outputs[release]
    expected=json.loads((src/reference).read_text())
    report=json.loads((out/"export.json").read_text())
    hashes={file:sha(out/file) for file in ("submission-top10.txt","submission.csv","submission.csv.gz")}
    cols={"submission-top10.txt":"packed_sha256","submission.csv":"csv_sha256","submission.csv.gz":"csv_gz_sha256"}
    if number>=206:
        hashes["scores.npy"]=sha(out/"scores.npy")
        cols["scores.npy"]="score_vector_sha256"
    for file,key in cols.items():
        if hashes[file]!=report[key]:raise RuntimeError(f"Export metadata differs from actual bytes of {file}")
    if hashes["submission-top10.txt"]!=expected["packed_sha256"]:raise RuntimeError("The packed file differs from the frozen "+release+" release")
    if number>=206 and any(hashes[name]!=expected[key] for name,key in cols.items()):
        raise RuntimeError("The "+release+" score or submission hashes differ from the frozen release")
    print(json.dumps({"output":str(out),"sha256":hashes,"matches_frozen_release":{name:value==expected[cols[name]] for name,value in hashes.items()}},indent=2))

if __name__=="__main__":main()
