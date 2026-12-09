"""Build the portable source archive, including frozen choices and zero learned weights."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = ROOT / "results_v2"

BASE = ("reproduce.py", "requirements.txt", "fetch.py", "features.py", "history.py",
        "nn.py", "text_features.py", "text_kernel.cpp", "relative.py", "context_features.py",
        "context_features.cpp", "latent.py", "latent_kernel.cpp", "boost.py",
        "boost_select.py", "cat_rank.py", "evaluate.py", "earlier_fold.py", "finish.py",
        "data/pack_submission.py")
SOURCE = ("README_ru.md", "requirements-extra.txt", "reproduce_v2.py", "package_v2.py",
          "ensemble.py", "stack.py", "ensemble.md", "manifest.json", "boost_v2.py",
          "neural_deepset.py", "pctr_text_net.py", "sparse_rank.py", "sparse_features.cpp",
          "pretrained.py", "pretrained.cpp", "PRETRAINED.md",
          "history_context.py", "history_context.cpp", "rubert_pilot.py", "rubert_pilot.json")
SETTINGS = ("models/vechistory.json", "models/veclambda.json", "models/shallow.json",
            "neural/choice.json", "pctr_neural/choice.json", "sparse_choice.json")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT/"solution.zip")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    files = {path: ROOT/path for path in BASE}
    for path in SOURCE:
        files["v2/"+path] = HERE/path
    files["README.md"] = HERE/"README_ru.md"
    legacy = ROOT/"README_v1.md"
    files["README_v1.md"] = legacy if legacy.exists() else ROOT/"README_solution.md"
    def snapshot(name, current):
        # The extracted submission can itself be archived again.
        saved = HERE/"frozen"/name
        files["v2/frozen/"+name] = saved if saved.exists() else current
    snapshot("choice.json",OUTPUT/"choice.json")
    snapshot("validation.json",OUTPUT/"validation.json")
    snapshot("cat_candidate.json",ROOT/"cache/cat_candidate.json")
    for path in SETTINGS:
        snapshot(path,HERE/path)
    if (OUTPUT/"export.json").is_file() or (HERE/"frozen/export.json").is_file():
        snapshot("export.json",OUTPUT/"export.json")
    choice = json.loads(files["v2/frozen/choice.json"].read_text())
    manifest = json.loads(files["v2/manifest.json"].read_text())
    digest = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    if choice["manifest_hash"] != digest or choice["manifest"] != manifest:
        raise ValueError("Frozen weights and model manifest do not match")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        path=Path(tmp)/"solution.zip"
        with ZipFile(path,"w",compression=ZIP_DEFLATED,compresslevel=9) as z:
            for name,source in sorted(files.items()):
                if name=="README.md":
                    text=source.read_text().replace("(PRETRAINED.md)", "(v2/PRETRAINED.md)")
                    z.writestr(name,text)
                else:
                    z.write(source,name)
        with ZipFile(path) as z:
            assert z.testzip() is None and len(z.namelist())==len(files)
        path.replace(args.output)
    print(args.output,len(files),"files",args.output.stat().st_size,"bytes",flush=True)

if __name__=="__main__":
    main()
