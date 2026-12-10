"""Audit the fixed top-ten boundary swap on the original eligible queries."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import paired_delta
from v12.text_margin_shift import summarize

OUT=ROOT/"results_v15/metric"


def data():
    keys=["day","query_index"]
    candidate=pd.read_csv(OUT/"per_query.csv.gz",float_precision="round_trip")
    v12=pd.read_csv(ROOT/"results_v12/text_margin/per_query.csv.gz",usecols=keys+["candidate"],
                    float_precision="round_trip").rename(columns={"candidate":"original_v12"})
    actual=pd.read_csv(ROOT/"results_all_days/per_query.csv.gz",
                       usecols=keys+["search_id","blend_1pct","v3","n_contacts"],
                       dtype={"search_id":str},float_precision="round_trip")
    odds=pd.read_csv(ROOT/"results_v11/shift/oof_query_odds.csv.gz",
                     usecols=["day","search_id","pooled_odds"],dtype={"search_id":str})
    joined=candidate.merge(v12,on=keys,validate="one_to_one").merge(actual,on=keys,validate="one_to_one")
    joined=joined.merge(odds,on=["day","search_id"],validate="one_to_one")
    if len(joined)!=31_292:
        raise ValueError("Missing or repeated eligible search")
    np.testing.assert_allclose(joined.v12,joined.original_v12,atol=2e-15,rtol=0)
    np.testing.assert_allclose(joined.blend99,joined.blend_1pct,atol=2e-15,rtol=0)
    return joined,odds


def main():
    joined, _ = data()
    choice=json.loads((ROOT/"results_v11/shift/report.json").read_text())["method"]["clips"]
    result={"method":"Fixed OOF test/train density ratios from V11. No refit or selection.",
            "eligible":len(joined),
            "candidate_digest":hashlib.sha256((OUT/"per_query.csv.gz").read_bytes()).hexdigest(),
            "weights": {}, "contacts": {}}
    for scope,rows in [("all",joined),("days3_4",joined[joined.day>=3]),("day4",joined[joined.day==4])]:
        result["weights"][scope]={}
        for name,clip in {"unweighted":None,**choice}.items():
            stats=summarize(rows.rename(columns={"v12":"v9"}),clip)
            result["weights"][scope][name]={"candidate":stats["v12"],"eligible":stats["n"],"ess":stats["ess"],
                                            "vs_v12":stats["v9"],"vs_99_1":stats["blend99"]}
    for name,p in [("label_with_contact",joined.n_contacts>0),("click_only",joined.n_contacts==0)]:
        rows=joined[p]
        result["contacts"][name]={"vs_v12":paired_delta(rows.candidate,rows.v12),
                                  "vs_99_1":paired_delta(rows.candidate,rows.blend99)}
    (OUT/"shift_and_contacts.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({s:stats["primary"] for s,stats in result["weights"].items()},indent=2))


if __name__=="__main__":
    main()
