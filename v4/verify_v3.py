"""Verify byte-for-byte carryover and every packed test position after the v4 freeze."""
import base64
from pathlib import Path
import sys
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluate import PreparedNDCG
from v2.ensemble import Split, top_indices, write_json
from v4.gate import OUT, ROOT, V3, V4, read_json, sha


def main() -> None:
    state = read_json(OUT/"state.json")
    if not state["frozen"] or any(s["accepted"] for s in state["steps"]):
        raise ValueError("this identity check applies to a frozen v4 with no accepted changes")
    original = ROOT/"results_v3"
    earlier_audit = read_json(original/"validation.json")
    export = read_json(original/"export.json")
    hashes = {}
    for split in ("valid", "early", "test"):
        filename=f"final_{split}.npy"
        hashes[split]=sha(V4/filename)
        if hashes[split] != sha(V3/filename):
            raise ValueError(f"{split} predictions differ from v3")
    result = {"predictions_identical_to_v3": True, "prediction_file_sha256": hashes,
              "days2_and4_previously_audited": True, "accepted_v4": []}
    for day, split in [(2,Split("early")), (4,Split(4))]:
        part = "early" if day==2 else "valid"
        pred = np.load(V4/f"final_{part}.npy",mmap_mode="r")[split.score_rows]
        metric = PreparedNDCG(split.group,split.item,split.y)
        score = metric.mean(pred)
        np.testing.assert_allclose(score,earlier_audit[f"day{day}"]["ndcg"]["final"],atol=2e-15,rtol=0)
        result[f"day{day}"] = {"ndcg":score,"queries":len(metric.ideal),
                               "eligible":int((metric.ideal>0).sum()),"delta_to_v3":0.0}
    oof = pd.read_csv(V3/"selection/shortlist/day3_oof.csv.gz")
    result["day3_oof"]={"ndcg":float(oof.candidate.mean()),"eligible":len(oof)}
    split=Split("test")
    pred=np.load(V4/"final_test.npy",mmap_mode="r")
    expected,sizes=top_indices(split,pred)
    packed=original/"submission-top10.txt"
    header,fingerprint,b64=packed.read_text(encoding="ascii").splitlines()
    if header!="BOOTCAMP-TOP10-1" or fingerprint!=export["test_fingerprint"]:
        raise ValueError("official output header or test fingerprint mismatch")
    dtype="u1" if sizes.max()<=256 else "<u2" if sizes.max()<=65536 else "<u4"
    raw=np.frombuffer(zlib.decompress(base64.b64decode(b64,validate=True)),dtype=dtype)
    np.testing.assert_array_equal(raw,expected)
    result["test"]={"rows":len(pred),"queries":len(sizes),"verified_positions":len(raw),
                    "packed_path":"results_v3/submission-top10.txt","packed_bytes":packed.stat().st_size,
                    "packed_sha256":sha(packed)}
    if result["test"]["packed_sha256"]!=export["packed_sha256"]:
        raise ValueError("packed artifact changed")
    write_json(OUT/"release_identity.json",result)
    print(result)


if __name__=="__main__":
    main()
