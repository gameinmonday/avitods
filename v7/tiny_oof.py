"""Cross-fit the small V6 probability model on complete search lists for stacking."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter

for variable in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable]="1"

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from v6 import tiny
from v6.tiny_data import csv_data, cache_signature
from v6.tiny_train import _query_split

FOLDS=3
SALT=b"tiny-oof-v7"


def assignment(search_id):
    """Stable for the same textual query ID regardless of input order or date."""
    digest=hashlib.blake2b(search_id.encode("utf-8"),digest_size=8,person=SALT).digest()
    return int.from_bytes(digest,"little")%FOLDS


def window(days,stage):
    if (days<0).any():
        raise ValueError("Contest windows require a nonnegative day")
    if stage=="valid":
        return days<3
    if stage=="early":
        return days<2
    return np.ones(len(days),dtype=bool)


def folds_from_csv(path, data):
    folds=np.empty(len(data.group),dtype=np.uint8)
    start=0
    known={}
    for frame in pd.read_csv(path,usecols=["search_id"],dtype={"search_id":"string"},
                             keep_default_na=False,chunksize=175000):
        inv,unique=pd.factorize(frame["search_id"],sort=False)
        mapped=np.empty(len(unique),dtype=np.uint8)
        for i,key in enumerate(unique):
            if key not in known:
                known[key]=assignment(key)
            mapped[i]=known[key]
        folds[start:start+len(frame)]=mapped[inv]
        start+=len(frame)
    if start!=len(data.group):
        raise ValueError("The raw IDs and model rows have different lengths")
    low=np.full(int(data.group.max())+1,FOLDS,dtype=np.uint8)
    high=np.zeros_like(low)
    np.minimum.at(low,data.group,folds)
    np.maximum.at(high,data.group,folds)
    if not np.array_equal(low,high):
        raise ValueError("A search list spans multiple stacking folds")
    return folds


def fingerprint(scores):
    return hashlib.sha256(np.ascontiguousarray(scores).view(np.uint8)).hexdigest()


def save_array(path,data):
    temp=path.with_suffix(".partial.npy")
    np.save(temp,data)
    temp.replace(path)


def save_report(path,record):
    tmp=path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def one_fold(arguments):
    input_csv,cache,output,stage,fold,assignment_path,threads=arguments
    began=perf_counter()
    d=csv_data(input_csv,cache)
    allowed=window(d.day,stage)
    membership=np.load(assignment_path,mmap_mode="r")
    held_rows=np.flatnonzero(allowed & (membership==fold))
    fit_mask=allowed & (membership!=fold)
    if not len(held_rows) or not fit_mask.any():
        raise ValueError("Need nonempty fit and held-out search lists")
    # Use the same deterministic unlabeled split as the model's actual training
    # routine, then verify both gradient and calibration query IDs independently.
    core,sizes,cal_rows,cal_count,cal_day=_query_split(d.group,d.day,fit_mask,tiny.DEFAULTS["seed"])
    held_groups=np.unique(d.group[held_rows])
    core_groups=np.unique(d.group[core])
    cal_groups=np.unique(d.group[cal_rows])
    overlap_core=len(np.intersect1d(held_groups,core_groups,assume_unique=True))
    overlap_cal=len(np.intersect1d(held_groups,cal_groups,assume_unique=True))
    if overlap_core or overlap_cal or len(np.intersect1d(core_groups,cal_groups,assume_unique=True)):
        raise ValueError("Training, calibration and OOF query sets must be disjoint")
    if len(core)+len(cal_rows)!=int(fit_mask.sum()) or len(sizes)!=len(core_groups) or cal_count!=len(cal_groups):
        raise ValueError("Unaccounted model training rows or search lists")
    if np.any(~allowed[core]) or np.any(~allowed[cal_rows]) or np.any(~allowed[held_rows]):
        raise ValueError("A row exceeds the authorized training window")
    dest=Path(output)
    model_path=dest/f"{stage}_fold{fold}.pt"
    model,spec=tiny.train_checkpoint(d,fit_mask,model_path,threads=threads)
    stats=spec["diagnostics"]
    if (len(core),len(cal_rows),len(core_groups),len(cal_groups),cal_day)!=(
            stats["fit_rows"],stats["cal_rows"],stats["fit_queries"],stats["cal_queries"],stats["cal_day"]):
        raise ValueError("The audited split does not match the fitted checkpoint")
    del model
    model,spec=tiny.load_checkpoint(model_path)
    probabilities=tiny.predict_proba(model,spec,d,held_rows)
    save_array(dest/f"{stage}_fold{fold}_probs.npy",probabilities)
    result={
        "fold":fold,"held_rows":len(held_rows),"held_queries":len(held_groups),
        "gradient_rows":len(core),"calibration_rows":len(cal_rows),
        "gradient_queries":len(core_groups),"calibration_queries":len(cal_groups),
        "gradient_days":np.unique(d.day[core]).astype(int).tolist(),"calibration_day":int(cal_day),
        "held_overlap_gradient_queries":overlap_core,"held_overlap_calibration_queries":overlap_cal,
        "gradient_query_ids_sha256":fingerprint(core_groups),"calibration_query_ids_sha256":fingerprint(cal_groups),
        "held_query_ids_sha256":fingerprint(held_groups),"held_row_ids_sha256":fingerprint(held_rows),
        "checkpoint_sha256":hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "prediction_sha256":fingerprint(probabilities),"fit_and_predict_seconds":round(perf_counter()-began,2),
    }
    print(stage,"fold",fold,"OOF scored",len(held_rows),"rows",len(held_groups),"queries",flush=True)
    return result


def run(stage,input_csv,cache,output,jobs,threads):
    start=perf_counter()
    output.mkdir(parents=True,exist_ok=True)
    d=csv_data(input_csv,cache)
    allowed=window(d.day,stage)
    rows=np.flatnonzero(allowed)
    if not len(rows):
        raise ValueError("Training window is empty")
    global_folds=folds_from_csv(input_csv,d)
    active_folds=global_folds[rows]
    if np.unique(active_folds).size!=FOLDS:
        raise ValueError("Expected three nonempty stacking folds")
    with tempfile.TemporaryDirectory(dir=output,prefix=f"{stage}-") as work:
        assignment_path=Path(work)/"all_row_folds.npy"
        np.save(assignment_path,global_folds)
        args=[(input_csv,cache,output,stage,j,assignment_path,threads) for j in range(FOLDS)]
        if jobs==1:
            audits=[one_fold(arg) for arg in args]
        else:
            ctx=multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=jobs,mp_context=ctx) as pool:
                audits=list(pool.map(one_fold,args))
    probs=np.empty((len(rows),3),dtype=np.float32)
    coverage=np.zeros(len(rows),dtype=np.uint8)
    for audit in audits:
        j=audit["fold"]
        subset=active_folds==j
        values=np.load(output/f"{stage}_fold{j}_probs.npy",mmap_mode="r")
        if values.shape!=(int(subset.sum()),3) or audit["held_row_ids_sha256"]!=fingerprint(rows[subset]):
            raise ValueError("Misaligned fold outputs")
        if not np.isfinite(values).all() or np.any(values<0) or not np.allclose(values.sum(1),1.,atol=2e-6,rtol=0):
            raise ValueError("Invalid probability columns")
        probs[subset]=values
        coverage[subset]+=1
    if np.any(coverage!=1):
        raise ValueError("Each training row must have exactly one out-of-fold forecast")
    save_array(output/f"{stage}_rows.npy",rows)
    save_array(output/f"{stage}_fold.npy",active_folds)
    save_array(output/f"{stage}_probs.npy",probs)
    record={"stage":stage,"class_order":[0,1,3],"fold_assignment":"BLAKE2b-64 little-endian of search_id, personalized tiny-oof-v7, modulo 3",
            "fit_window_days":np.unique(d.day[rows]).astype(int).tolist(),"rows":len(rows),
            "queries":len(np.unique(d.group[rows])),"coverage_min":int(coverage.min()),"coverage_max":int(coverage.max()),
            "rows_sha256":fingerprint(rows),"probabilities_sha256":fingerprint(probs),
            "input_cache_id":cache_signature(input_csv),"folds":audits,"wall_seconds":round(perf_counter()-start,2)}
    save_report(output/f"{stage}_audit.json",record)
    print("verified",stage,len(rows),"OOF rows",record["queries"],"queries",record["wall_seconds"],"seconds",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["valid","early","test"])
    parser.add_argument("--train",type=Path,default=ROOT/"data/train.csv.gz")
    parser.add_argument("--output",type=Path,default=ROOT/"v7/oof")
    parser.add_argument("--cache-dir",type=Path,default=ROOT/"v7/feature_cache")
    parser.add_argument("--jobs",type=int,choices=[1,2,3],default=3)
    parser.add_argument("--threads",type=int,choices=[1,2],default=1)
    args=parser.parse_args()
    if args.jobs*args.threads>4:
        parser.error("Use a total of at most four CPU threads")
    run(args.stage,args.train,args.cache_dir,args.output,args.jobs,args.threads)
