"""Reproduce the V15 boundary exchange and verify all packed ranks from test-only score files."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"v3")]
from v15.metric_boundary import Boundary, GRID
from v8.data import BASE
from v3.release import PackingReference, export_files, sha, KEYS, TYPES
from v8.pack_candidate import changed_sets
from data.pack_submission import pack_submission

REFERENCE={
    "blend99": ("results_v7/fixed01/submission-top10.txt","c03684a4ae90b6f76c7d7a56952111160c80d0d48d613e6b017711d115838ec0"),
    "v12": ("results_v12/text_margin/submission/submission-top10.txt","ee24918a7abd623638e01c5d8c9c1fb0d518d21dcd3b2621b57620b4be206363"),
}


def files(root):
    cfg=json.loads((root/"v2/frozen/choice.json").read_text())
    manifest=cfg["manifest"]["anchor"]+cfg["manifest"]["candidates"]
    table={entry["name"]:entry["test"] for entry in manifest}
    return {
        "group":"cache/g_test.npy","item":"cache/item_test.npy","v3":"v3/final_test.npy",
        "tiny":"v6/tiny/pred_test.npy","prob":"v6/tiny/probs_test.npy","phrase":"results_v9/text/phrase_test.npy",
        **{name:table[name] for name in BASE},"hard16":"v3/shortlist/family_test.npy",
    }


def decisions(root,choice):
    spec=json.loads(Path(choice).read_text())
    if not spec.get("passed") or not spec["cap"] in GRID: raise ValueError("Expected accepted frozen D3 decision")
    paths=files(root)
    arr={k:np.load(root/v,mmap_mode="r",allow_pickle=False) for k,v in paths.items()}
    ballots=np.column_stack([arr[name] for name in (*BASE,"hard16")])
    ranker=Boundary.__new__(Boundary)
    ranker.prepare(arr["group"],arr["item"],arr["v3"],ballots,arr["prob"],arr["tiny"],arr["phrase"])
    score,swaps=ranker.predict(spec["cap"])
    return paths,arr,ranker,score,swaps


def verified_reference(name,folder,keys,reference,score):
    filename,known_hash=REFERENCE[name]
    packed=folder/filename
    if packed.is_file():
        if sha(packed)!=known_hash: raise ValueError(f"{name} archived fingerprint differs")
        return reference.verify(packed,score)
    # Optional release references can be reconstructed from their test arrays.
    text=pack_submission(keys.assign(score=score))
    if hashlib.sha256(text.encode("ascii")).hexdigest()!=known_hash:
        raise ValueError(f"{name} reconstruction has the wrong packed hash")
    with tempfile.TemporaryDirectory() as tmp:
        packed=Path(tmp)/"baseline.txt"
        packed.write_text(text,encoding="ascii")
        return reference.verify(packed,score)


def diff(ref,left,right):
    different=left!=right
    sizes=np.minimum(ref.sizes,10)
    positions=np.arange(len(left))-np.repeat(ref.top_starts,sizes)
    return dict(changed_top1=int(different[ref.top_starts].sum()),changed_top9_positions=int(different[positions<9].sum()),
                changed_top10_order=int(np.logical_or.reduceat(different,ref.top_starts).sum()),
                changed_top10_set=changed_sets(left,right,ref.top_starts),changed_positions=int(different.sum()))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=ROOT,help="Directory containing test artifacts and frozen recipes")
    cli.add_argument("--choice",type=Path,default=ROOT/"results_v15/metric/choice.json",help="Frozen D3 choice")
    cli.add_argument("--out",type=Path,default=ROOT/"results_v15/metric/submission")
    opt=cli.parse_args()
    root=opt.root.resolve()
    out=opt.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    paths,arrays,x,score,swaps=decisions(root,opt.choice)
    keys=pd.read_csv(root/"data/test.csv.gz",usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS]
    ref=PackingReference(keys)
    # Independent row alignment. Raw strings produce lexical item positions and query boundaries.
    np.testing.assert_array_equal(ref.order,np.arange(len(keys)))
    np.testing.assert_array_equal(ref.positions,arrays["item"])
    np.testing.assert_array_equal(ref.groups,arrays["group"])
    fixed=verified_reference("blend99",root,keys,ref,x.blend99)
    txt=verified_reference("v12",root,keys,ref,x.v12)
    summary=export_files(root/"data",out,score,x.v12,["cutoff_consensus"],sha(opt.choice),REFERENCE["v12"][1])
    fresh=ref.verify(out/"submission-top10.txt",score)
    reports={"v12_minus_99_1":diff(ref,fixed,txt),"v15_minus_v12":diff(ref,txt,fresh),"v15_minus_99_1":diff(ref,fixed,fresh)}
    direct=reports["v15_minus_v12"]
    assert direct["changed_top9_positions"]==0 and direct["changed_top10_order"]==int(swaps.sum())
    assert direct["changed_positions"]==direct["changed_top10_set"]==int(swaps.sum())
    converted={k.replace("v2_manifest_hash","frozen_day3_sha256").replace("v2","v12"):v for k,v in summary.items()}
    converted.update(diff=reports,prediction_inputs=paths,recipe="V15 cutoff consensus",
                     hashes_of_predictions={k:sha(root/p) for k,p in paths.items()},test_only=True,
                     blend99_packed_sha256=REFERENCE["blend99"][1])
    (out/"export.json").write_text(json.dumps(converted,indent=2)+"\n")
    print(json.dumps({k:converted[k] for k in ("packed_sha256","packed_bytes","rows","queries","top_indices","diff")}),flush=True)


if __name__=="__main__":
    main()
