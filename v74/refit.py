"""Refit the frozen V2 sparse choice model with a single new signed-hashing allocation."""
import argparse
import ctypes as c
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np
from scipy import sparse
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from v2 import sparse_rank as original
from evaluate import group_starts

OUT=ROOT/"results_v74/sparse_seed"
SALT=0xA724BA91
DAYS={"0a":[0],"0b":[0],"1":[0],"2":[0,1],"late":[0,1,2],"test":[0,1,2,3,4]}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encoder():
    source=ROOT/"v2/sparse_features.cpp"
    original_text=source.read_text()
    needle="static uint32_t mix(uint32_t x) {"
    if original_text.count(needle)!=1:raise ValueError("Unexpected published encoder source")
    body=original_text.replace(needle,needle+f"\n    x ^= 0x{SALT:08x}U;")
    src=OUT/"seeded.cpp"
    so=OUT/"seeded.so"
    if not src.exists() or src.read_text()!=body or not so.exists():
        src.write_text(body)
        subprocess.run(["g++","-O3","-fPIC","-shared","-std=c++17",str(src),"-o",str(so)],check=True)
    lib=c.CDLL(str(so))
    i32=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    f32=np.ctypeslib.ndpointer(np.float32,flags="C_CONTIGUOUS")
    lib.encode.argtypes=[i32,i32,i32,i32,i32,c.c_int,c.c_int,i32,i32,f32]
    lib.encode.restype=c.c_int
    return lib


def drop_pages(rows):
    import mmap
    for v in vars(rows).values():
        if isinstance(v,np.memmap):
            v._mmap.madvise(mmap.MADV_DONTNEED)


def packed(rows,lib,ix):
    # Two streaming passes bound peak RSS while keeping the exact original CSR and row order.
    ptr=np.zeros(len(ix)+1,dtype=np.int32)
    offset=0
    for block in rows.blocks(lib,ix):
        n=block.shape[0]
        ptr[offset+1:offset+n+1]=np.diff(block.indptr)
        offset+=n
        drop_pages(rows)
    np.cumsum(ptr,out=ptr)
    indices=np.empty(int(ptr[-1]),np.int32); vals=np.empty(len(indices),np.float32)
    offset=0
    for block in rows.blocks(lib,ix):
        n=block.shape[0]
        lo,hi=ptr[offset],ptr[offset+n]
        indices[lo:hi]=block.indices
        vals[lo:hi]=block.data
        offset+=n
        drop_pages(rows)
    assert offset==len(ix)
    return sparse.csr_matrix((vals,indices,ptr),shape=(len(ix),original.D),copy=False)


def fit_w(root,lib,days):
    r=original.Rows(root,"train")
    selected=np.flatnonzero(np.isin(r.days,days))
    group=r.groups[selected]
    starts=group_starts(group); sizes=np.diff(np.r_[starts,len(selected)])
    # Slice to historical dates before reading target values or calculating active query masks.
    y=r.arr("y")[selected]
    use=np.add.reduceat(y,starts,dtype=np.int32)>0
    mask=np.repeat(use,sizes); sizes=sizes[use]; ids=selected[mask]
    target=y[mask].astype(np.float32)
    starts=sizes.cumsum()-sizes
    target/=np.repeat(original.ideal_gain(target,starts),sizes)
    mass=np.add.reduceat(target,starts)
    uniform=np.repeat(mass/sizes,sizes).astype(np.float32)
    x=packed(r,lib,ids)
    del r;gc.collect()
    diagonal=np.zeros(original.D,np.float32)
    for lo in range(0,len(ids),original.CHUNK):
        block=x[lo:lo+original.CHUNK]
        block.data **= 2
        diagonal+=block.T @ uniform[lo:lo+original.CHUNK]
    print("fit",days,len(ids),len(sizes),x.nnz,flush=True)
    return original.fit((x,starts,sizes,target,mass,diagonal),12.)


def run(stage):
    import resource
    start=time.monotonic()
    OUT.mkdir(parents=True,exist_ok=True)
    lib=encoder()
    folders={"0a":ROOT/"results_all_days/work/day0_fold0","0b":ROOT/"results_all_days/work/day0_fold1",
             "1":ROOT/"all_days/work/day1","2":ROOT/"fold2"}
    root=folders.get(stage,ROOT)
    weights=fit_w(root,lib,DAYS[stage]);gc.collect()
    np.save(OUT/f"weights_{stage}.npy",weights)
    rows=original.Rows(root,"train" if stage=="late" else "test")
    eval_days=[3,4] if stage=="late" else [stage]
    for day in eval_days:
        ix=np.flatnonzero(rows.days==day) if stage=="late" else np.arange(len(rows.groups))
        # Original sparse choice uses the full score (lexical_residual=False).
        score=original.predict(rows,lib,ix,[weights])[:,0].copy()
        assert len(score)==len(ix) and np.isfinite(score).all()
        np.save(OUT/f"pred_{day}.npy",score)
        drop_pages(rows)
        print("pred",day,len(ix),flush=True)
    record=dict(stage=stage,training_days=DAYS[stage],evaluation=eval_days,seconds=round(time.monotonic()-start,2),
                max_rss_MiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),
                seed=SALT,original_source=sha(ROOT/"v2/sparse_features.cpp"),seeded_source=sha(OUT/"seeded.cpp"))
    (OUT/f"refit_{stage}.json").write_text(json.dumps(record,indent=2))
    print(record,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=DAYS)
    run(p.parse_args().stage)
