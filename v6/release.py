"""Audit the V6 outcome only after the single candidate's gate is frozen."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"v3"))
from evaluate import PreparedNDCG, paired_delta
from v2.ensemble import Split, write_json
from v3.release import PackingReference, KEYS, TYPES, export_files
from v4.gate import read_json, sha

OUTPUT=ROOT/"results_v6"
V6=ROOT/"v6"
V3=ROOT/"v3"


def release(state: dict) -> None:
    if not state["frozen"] or len(state["steps"])!=1:
        raise ValueError("the single-candidate assessment must be frozen before release")
    step=state["steps"][0]
    accepted=[step["name"]] if step["accepted"] else []
    proof={}
    for part in ("valid","early","test"):
        name=f"final_{part}.npy"
        proof[part]={"final":sha(V6/name),"v3":sha(V3/name)}
        if not accepted and proof[part]["final"]!=proof[part]["v3"]:
            raise ValueError(f"{part} scores changed without an accepted extension")
    outcome=read_json(V6/"selection"/step["name"]/"assessment.json")
    report={"baseline":"v3", "previously_audited_days":[2,4],"accepted":accepted,
            "day3_oof":{"positive_queries":outcome["delta"]["n"],"v3":outcome["incumbent_oof"],
                        "candidate_blend":outcome["candidate_oof"],
                        "final":outcome["candidate_oof"] if accepted else outcome["incumbent_oof"]}}
    for day, split in [(2,Split("early")),(4,Split(4))]:
        part="early" if day==2 else "valid"
        old=np.load(V3/f"final_{part}.npy",mmap_mode="r")[split.score_rows]
        new=np.load(V6/f"final_{part}.npy",mmap_mode="r")[split.score_rows]
        met=PreparedNDCG(split.group,split.item,split.y)
        elig=met.ideal>0
        baseline=met.per_query(old)[elig]
        final=met.per_query(new)[elig]
        day_stats={"queries":len(elig),"positive_queries":int(elig.sum()),
                   "pctr":met.mean(split.pctr),"v3":float(baseline.mean()),
                   "final":float(final.mean()),"delta":paired_delta(final,baseline)}
        if (ROOT/step["candidate"][part]).is_file():
            cand=split.read(step["candidate"])
            cand_per=met.per_query(cand)[elig]
            day_stats["tiny_decision_standalone"]=float(cand_per.mean())
            if day==4:
                pctr=met.per_query(split.pctr)[elig]
                transfer={"evaluation_day":4,"checkpoint_training_days":[0,1,2],
                          "descriptive_check":True,"previously_audited_day":True,
                          "retuned_on_evaluation_day":False,"queries":len(elig),
                          "positive_queries":int(elig.sum()),
                          "ndcg":{"tiny_decision":float(cand_per.mean()),"pctr":float(pctr.mean()),
                                  "v3":float(baseline.mean())},
                          "tiny_minus_pctr":paired_delta(cand_per,pctr),
                          "tiny_minus_v3":paired_delta(cand_per,baseline)}
                OUTPUT.mkdir(exist_ok=True)
                write_json(OUTPUT/"standalone_day4.json",transfer)
        report[f"day{day}"]=day_stats
    OUTPUT.mkdir(exist_ok=True)
    write_json(OUTPUT/"validation.json", report)
    base_path=ROOT/"results_v3/submission-top10.txt"
    old_hash=sha(base_path)
    if old_hash!=read_json(ROOT/"results_v3/export.json")["packed_sha256"]:
        raise ValueError("incumbent packed file changed")
    new=np.load(V6/"final_test.npy",mmap_mode="r")
    if accepted:
        base=np.load(V3/"final_test.npy",mmap_mode="r")
        details=export_files(ROOT/"data",OUTPUT,new,base,accepted,state["v3_state_sha256"],old_hash)
        details={k.replace("v2_manifest_hash","v3_state_sha256").replace("v2","v3"):v
                 for k,v in details.items()}
        details["submission_path"]="results_v6/submission-top10.txt"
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
