"""Audit matched prior-period queries and verify or export the frozen V5 submission."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
# The v3 release utility also works as a standalone script and imports common by name.
sys.path.insert(0,str(ROOT/"v3"))
from evaluate import PreparedNDCG, paired_delta
from v2.ensemble import Split, write_json
from v3.release import PackingReference, KEYS, TYPES, export_files
from v4.gate import read_json, sha

OUTPUT=ROOT/"results_v5"
V5=ROOT/"v5"
V3=ROOT/"v3"


def audit(accepted: list[dict]) -> dict:
    champion=V3/"selection/shortlist/day3_oof.csv.gz"
    chosen=V5/"selection"/accepted[-1]["name"]/"day3_oof.csv.gz" if accepted else champion
    old=pd.read_csv(champion)
    new=pd.read_csv(chosen)
    np.testing.assert_array_equal(old.query_index,new.query_index)
    np.testing.assert_array_equal(old.fold,new.fold)
    oof=paired_delta(new.candidate,old.candidate)
    report={"baseline":"v3", "previously_audited_days":[2,4],
            "accepted":[s["name"] for s in accepted],
            "day3_oof":{"positive_queries":len(old),"v3":float(old.candidate.mean()),
                        "final":float(new.candidate.mean()),"delta":oof}}
    for day, split in [(2,Split("early")),(4,Split(4))]:
        part="early" if day==2 else "valid"
        old=np.load(V3/f"final_{part}.npy",mmap_mode="r")[split.score_rows]
        new=np.load(V5/f"final_{part}.npy",mmap_mode="r")[split.score_rows]
        met=PreparedNDCG(split.group,split.item,split.y)
        elig=met.ideal>0
        baseline=met.per_query(old)[elig]
        final=met.per_query(new)[elig]
        report[f"day{day}"]={"queries":len(elig),"positive_queries":int(elig.sum()),
                            "pctr":met.mean(split.pctr),"v3":float(baseline.mean()),
                            "final":float(final.mean()),"delta":paired_delta(final,baseline)}
    return report


def release(state: dict) -> None:
    if not state["frozen"] or len(state["steps"])!=len(state["order"]):
        raise ValueError("release requires the completed and frozen selection")
    accepted=[s for s in state["steps"] if s["accepted"]]
    proof={}
    for part in ("valid","early","test"):
        name=f"final_{part}.npy"
        proof[part]={"final":sha(V5/name),"v3":sha(V3/name)}
        if not accepted and proof[part]["final"]!=proof[part]["v3"]:
            raise ValueError(f"{part} scores changed without an accepted extension")
    report=audit(accepted)
    OUTPUT.mkdir(exist_ok=True)
    write_json(OUTPUT/"validation.json", report)
    base_path=ROOT/"results_v3/submission-top10.txt"
    old_hash=sha(base_path)
    if old_hash!=read_json(ROOT/"results_v3/export.json")["packed_sha256"]:
        raise ValueError("incumbent packed file changed")
    new=np.load(V5/"final_test.npy",mmap_mode="r")
    if accepted:
        base=np.load(V3/"final_test.npy",mmap_mode="r")
        details=export_files(ROOT/"data", OUTPUT, new, base, [s["name"] for s in accepted],
                             state["v3_state_sha256"], old_hash)
        # export_files is the official v3 helper. It names its previous version v2.
        details={k.replace("v2_manifest_hash","v3_state_sha256").replace("v2","v3"):v
                 for k,v in details.items()}
        details["submission_path"]="results_v5/submission-top10.txt"
    else:
        test=pd.read_csv(ROOT/"data/test.csv.gz",usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS]
        ref=PackingReference(test)
        indices=ref.verify(base_path,new)
        details={"rows":len(new),"queries":len(ref.sizes),"top_indices":len(indices),
                 "identical_to_v3_packed":True,"test_fingerprint":ref.fingerprint,
                 "packed_bytes":base_path.stat().st_size,"packed_sha256":old_hash,
                 "submission_path":"results_v3/submission-top10.txt"}
    details["prediction_file_sha256"]=proof
    write_json(OUTPUT/"export.json",details)
    print({"day2":report["day2"],"day4":report["day4"],"packed":details["submission_path"]})


if __name__=="__main__":
    release(read_json(V5/"selection/state.json"))
