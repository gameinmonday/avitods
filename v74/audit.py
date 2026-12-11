"""Audit hash collisions on observed token interactions and replay the original allocation."""
import ctypes
import json
import os
from pathlib import Path
import sys
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from v74.refit import OUT,SALT,encoder,fit_w,original


def bucket(raw,seed):
    x=raw^np.uint32(seed)
    x=x^(x>>16)
    x=x*np.uint32(0x7feb352d)
    x=x^(x>>15)
    x=x*np.uint32(0x846ca68b)
    x=x^(x>>16)
    return (x&np.uint32(524287)).astype(np.uint64)


def collision_pairs(indices):
    _,counts=np.unique(indices,return_counts=True)
    return int((counts*(counts-1)//2).sum())


def main():
    folder=ROOT/"fold2"
    rows=original.Rows(folder,"train")
    sel=np.flatnonzero(rows.days==0)[:20000]
    q=rows.qtable[rows.qids[sel]].astype(np.uint64)[:,:,None]
    t=rows.ttable[rows.tids[sel]].astype(np.uint64)[:,None,:]
    keys=np.unique(((q<<32)+t)[(q>=2)&(t>=2)])
    a=(keys>>32).astype(np.uint32);b=keys.astype(np.uint32)
    raw=np.uint32((10*0x9e3779b9)&0xffffffff)+a*np.uint32(0x85ebca6b)+b
    old=bucket(raw,0); new=bucket(raw,SALT)
    collisions={"sample":"distinct observed query-token/title-token pairs (tag 10) in the first 20000 day-0 impressions in fold2/train",
                "keys":len(keys),"original_colliding_pairs":collision_pairs(old),
                "new_colliding_pairs":collision_pairs(new),"pairs_colliding_in_both":collision_pairs((old<<19)+new)}
    del rows
    # Load a previously compiled reference library read-only; no writes into V2.
    ref=ctypes.CDLL(str(ROOT/"v2/sparse_features.so"))
    ref.encode.argtypes=encoder().encode.argtypes
    ref.encode.restype=ctypes.c_int
    w=fit_w(folder,ref,[0,1])
    test=original.Rows(folder,"test")
    replay=original.predict(test,ref,np.arange(len(test.groups)),[w])[:,0]
    published=np.load(ROOT/"v2/sparse_early.npy",mmap_mode="r")
    error=np.abs(replay.astype(float)-published.astype(float))
    replay_info={"rows":len(error),"bit_identical":bool(np.array_equal(replay,published)),
                 "max_abs_logit_error":float(error.max()),"mean_abs_logit_error":float(error.mean())}
    result={"hash_collisions":collisions,"original_day2_replay":replay_info}
    (OUT/"audit.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__=="__main__":main()
