"""Write an isolated chronological training corpus without carrying held-out targets."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np


def write_fold(source, dst, day):
    data = dst / "data"
    prov = dst / "provenance"
    data.mkdir(parents=True, exist_ok=True)
    prov.mkdir(parents=True, exist_ok=True)
    kept = [[], []]
    with gzip.open(source, "rt", encoding="utf-8", newline="") as src, gzip.open(data/"train.csv.gz", "wt", encoding="utf-8", newline="", compresslevel=1) as train_f, gzip.open(data/"test.csv.gz", "wt", encoding="utf-8", newline="", compresslevel=1) as test_f, open(data/"sample_submission.csv", "w", newline="") as sample:
        reader = csv.reader(src)
        cols = next(reader)
        off = cols.index("day")
        target = cols.index("target")
        assert target == len(cols)-1 and cols[:2] == ["search_id","item_id"]
        tr,te,sam = [csv.writer(f,lineterminator="\n") for f in (train_f,test_f,sample)]
        tr.writerow(cols)
        te.writerow(cols[:-1])
        sam.writerow(["search_id","item_id","score"])
        for i,row in enumerate(reader):
            d=int(row[off])
            if d<day:
                tr.writerow(row)
                kept[0].append(i)
            elif d==day:
                te.writerow(row[:-1])
                sam.writerow([*row[:2],0])
                kept[1].append(i)
    for key,rows in zip(("train","test"),kept):
        np.save(prov/(key+"_rows.npy"), np.array(rows,dtype="int64"))
    (prov/"split.json").write_text(json.dumps({"train_days":list(range(day)),"prediction_day":day,"training_rows":len(kept[0]),"evaluation_rows":len(kept[1]),"row_index":"zero-based physical data row in original train.csv.gz"},indent=2))
    print(len(kept[0]),len(kept[1]),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--day",type=int,required=True)
    a=p.parse_args()
    write_fold(a.source,a.out,a.day)
