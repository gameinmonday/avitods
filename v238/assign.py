"""Small CPU kernel for two mutually exclusive action types."""
from pathlib import Path
import ctypes as ct
from functools import lru_cache
import numpy as np
import os,subprocess
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v238'

@lru_cache(maxsize=1)
def kernel():
    src=ROOT/'v238/assign.cpp'
    target=OUT/'assign.so'
    OUT.mkdir(exist_ok=True,parents=True)
    env={**os.environ,'TMPDIR':str(OUT)}
    if not target.is_file() or src.stat().st_mtime>target.stat().st_mtime:
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(src),'-o',str(target)],env=env,check=True)
    lib=ct.CDLL(str(target))
    func=lib.assign
    I=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    F=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    func.argtypes=[ct.c_int,I,I,ct.c_int,ct.c_int,F,F,F,F,F,F]
    func.restype=ct.c_int
    return func

def assign(end,lo,lc,counts=None,weights=None):
    assert (counts is None)!=(weights is None)
    n=len(end)
    end=np.ascontiguousarray(end,dtype=np.int32)
    assert end[-1]==len(lo)==len(lc)
    lo=np.ascontiguousarray(lo,dtype=np.float64)
    lc=np.ascontiguousarray(lc,dtype=np.float64)
    if counts is not None:
        counts=np.ascontiguousarray(counts,dtype=np.int32)
        assert counts.shape==(n,2)
        weights=np.zeros(1);o=c=0
    else:
        counts=np.zeros(1,dtype=np.int32)
        weights=np.ascontiguousarray(weights,dtype=np.float64)
        assert weights.ndim==3 and weights.shape[0]==n
        o,c=(v-1 for v in weights.shape[1:])
        assert o>=1
    fo=np.empty(len(lo));fc=np.empty(len(lo));logz=np.zeros(n)
    status=kernel()(n,end,counts,o,c,weights,lo,lc,fo,fc,logz)
    if status:raise FloatingPointError(f'partition failed in slate {status-1}')
    return fo,fc,logz
