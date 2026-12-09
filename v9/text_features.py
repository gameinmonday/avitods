"""Compute label-free ordered phrase and model-number alignment in original CSV order."""
import argparse
import ctypes
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=ROOT/'results_v9/text'


def kernel():
    OUT.mkdir(exist_ok=True,parents=True)
    so=OUT/'phrase.so'; src=HERE/'text_phrase.cpp'
    if not so.is_file() or so.stat().st_mtime < max(src.stat().st_mtime,(ROOT/'text_kernel.cpp').stat().st_mtime):
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so));lib.v9_phrase_scores.argtypes=[ctypes.c_char_p,ctypes.c_size_t,np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS'),ctypes.c_int];return lib


def score(lib,queries,titles):
    data=('\0'.join(q+'\0'+t for q,t in zip(queries,titles))+'\0').encode();out=np.empty(len(queries),dtype=np.float32)
    if lib.v9_phrase_scores(data,len(data),out,len(out))!=len(out):raise ValueError('Malformed text data')
    return out


def prepare(which):
    lib=kernel();examples=score(lib,['хонор 600pro','хонор 600pro','iphone 14 pro','160х200','A2123200358'],['Honor 600 Pro, 512 ГБ','Honor 400 Pro, 512 ГБ','Чехол iPhone 15 Pro','матрас 160 × 200','A-2123200358 клапан']);assert examples[0]>examples[1] and examples[2]<0 and np.all(examples[3:]>0)
    arr=[]
    for df in pd.read_csv(ROOT/f'data/{which}.csv.gz',usecols=['query','title'],dtype=str,keep_default_na=False,chunksize=60000):
        arr.append(score(lib,df['query'],df['title']))
    out=np.concatenate(arr);assert len(out)==len(np.load(ROOT/f'cache/g_{which}.npy',mmap_mode='r'));dest=OUT/f'phrase_{which}.npy';tmp=dest.with_suffix('.partial.npy');np.save(tmp,out);tmp.replace(dest);print(which,len(out),np.min(out),np.max(out),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('part',choices=['train','test']);prepare(p.parse_args().part)
