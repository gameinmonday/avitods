"""Publish the round-three source overlay and compact reference reports."""
import argparse
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SOURCES=("v2/offer_shape.py","v3/README_ru.md","v3/assessment.md","v3/common.py",
         "v3/conditional_gate.py","v3/empirical/predict.py","v3/empirical/posterior.py",
         "v3/word_factor.py","v3/word_factor.cpp","v3/neural_pairs.py","v3/shortlist.py",
         "v3/shortlist_select.py","v3/rubert_encode.py","v3/rubert_head.py","v3/replay_round.py",
         "v3/release.py","v3/rank_shape.py","v3/package_round.py","v3/submit.py","v3/production.md")

def report(name,local):
    ref=HERE/"reference"/name
    return ref if ref.exists() else local

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"experiment_round3.zip")
    parser.add_argument("--solution",type=Path,help="Also build the complete production package from the published v2 source ZIP.")
    parser.add_argument("--base-zip",type=Path,default=ROOT/"results_v2/solution.zip",help="Path to the complete v2 source archive.")
    args=parser.parse_args()
    files={name:ROOT/name for name in SOURCES}
    state=report("state.json",HERE/"selection/state.json")
    result=json.loads(state.read_text())
    files["v3/reference/state.json"]=state
    for step in result["steps"]:
        name=step["name"]
        rel=f"selection/{name}/assessment.json"
        files["v3/reference/"+rel]=report(rel,HERE/rel)
    for rel in ("word_factor_choice.json","neural_pairs_choice.json",
                "shortlist/family_choice.json","rubert/pilot_day3.json"):
        files["v3/reference/"+rel]=report(rel,HERE/rel)
    for rel in ("validation.json","export.json"):
        path=report(rel,ROOT/"results_v3"/rel)
        if path.is_file():
            files["v3/reference/"+rel]=path
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        path=Path(tmp)/"source.zip"
        with ZipFile(path,"w",compression=ZIP_DEFLATED,compresslevel=9) as z:
            for name,src in sorted(files.items()):
                z.write(src,name)
        with ZipFile(path) as z:
            assert z.testzip() is None
            assert all(Path(n).suffix in {".json",".cpp",".md",".py"} for n in z.namelist())
        path.replace(args.output)
    print(args.output,len(files),"files",args.output.stat().st_size,"bytes")

    if args.solution:
        args.solution.parent.mkdir(parents=True,exist_ok=True)
        include=("v2/offer_shape.py","v3/common.py","v3/shortlist.py","v3/release.py",
                 "v3/submit.py","v3/production.md","v3/reference/state.json",
                 "v3/reference/shortlist/family_choice.json","v3/reference/validation.json",
                 "v3/reference/export.json")
        with tempfile.TemporaryDirectory(dir=args.solution.parent) as tmp:
            path=Path(tmp)/"source.zip"
            with ZipFile(path,"w",compression=ZIP_DEFLATED,compresslevel=9) as z, ZipFile(args.base_zip) as previous:
                if "v2/frozen/choice.json" not in previous.namelist():
                    raise ValueError("--base-zip must be the full v2 source archive with frozen weights.")
                for name in previous.namelist():
                    if name=="README.md" or name in include:
                        continue
                    z.writestr(name,previous.read(name))
                z.write(HERE/"production.md","README.md")
                for name in include:
                    z.write(files[name],name)
            with ZipFile(path) as z:
                assert z.testzip() is None
            path.replace(args.solution)
        print(args.solution,args.solution.stat().st_size,"bytes")

if __name__=="__main__":
    main()
