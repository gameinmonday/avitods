"""Unsupervised latent semantic matching, learned from early train query–title pairs."""
import ctypes as c
import json
import os
from pathlib import Path
import subprocess
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.utils.extmath import randomized_svd

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
NAMES = ["mean_cos", "idf_mean_cos", "mean_best_query", "idf_best_query", "mean_best_title",
         "idf_best_title", "worst_query_match", "best_word_pair"]
QW, TW = 9, 14

def load_kernel():
    so = CACHE / "latent_kernel.so"
    subprocess.run(["g++", "-std=c++17", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC",
                    str(ROOT / "latent_kernel.cpp"), "-o", str(so)], check=True)
    lib = c.CDLL(str(so))
    f32 = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    i32 = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    lib.corpus_fit.argtypes = [c.c_char_p, c.c_size_t]
    lib.freeze_vocab.argtypes = [c.c_int]
    lib.freeze_vocab.restype = c.c_int
    lib.token_rows.argtypes = [c.c_char_p, c.c_size_t, i32, c.c_int]
    lib.token_rows.restype = c.c_int
    lib.similarities.argtypes = [i32, c.c_int, i32, c.c_int, c.c_int, f32, f32, f32, f32, f32]
    return lib

def data(split):
    return pd.read_csv(ROOT / f"data/{split}.csv.gz", usecols=["query", "title", "day"],
                       keep_default_na=False, dtype={"query":str,"title":str},chunksize=100_000)

def row_words(series, lib, width):
    inverse, unique = pd.factorize(series, sort=False)
    buf = ("\0".join(unique) + "\0").encode()
    array = np.zeros((len(unique),width),dtype=np.int32)
    assert lib.token_rows(buf,len(buf),array,width)==len(unique)
    return array[inverse]

def incidence(x, vocab_size):
    counts = np.count_nonzero(x,axis=1).astype(np.int32)
    indptr = np.r_[np.int32(0),np.cumsum(counts,dtype=np.int32)]
    vals = np.repeat(1 / counts.clip(min=1).astype(np.float32),counts)
    return sparse.csr_matrix((vals,x[x!=0],indptr),shape=(len(x),vocab_size))

def fit(lib):
    # The hashed search ID ordering makes this early-stop vocabulary sample representative.
    seen = 0
    for d in data("train"):
        sample = d[d.day<=2]
        for col in ["title","query"]:
            buf = ("\0".join(sample[col].unique()) + "\0").encode()
            lib.corpus_fit(buf,len(buf))
        seen += len(sample)
        if seen > 440_000:
            break
    v = lib.freeze_vocab(22_000)
    print("vocabulary",v,flush=True)
    cooc = sparse.csr_matrix((v,v),dtype=np.float32)
    for d in data("train"):
        sample = d[d.day<=2]
        q = incidence(row_words(sample["query"],lib,QW),v)
        t = incidence(row_words(sample["title"],lib,TW),v)
        cooc += (q.T @ t).tocsr()
    sums_q = np.asarray(cooc.sum(1)).reshape(-1)
    sums_t = np.asarray(cooc.sum(0)).reshape(-1)
    qidf = np.log1p(sums_q.sum() / (1 + sums_q)).astype(np.float32)
    tidf = np.log1p(sums_t.sum() / (1 + sums_t)).astype(np.float32)
    coo=cooc.tocoo()
    observed=coo.data
    # Shrink PMI for rare co-occurrences, with smoothed context frequencies.
    smooth=sums_t**.75
    pmi=np.log(np.maximum(1.,observed*smooth.sum()/(sums_q[coo.row]*smooth[coo.col])))
    coo.data=(pmi*observed/(observed+1.5)).astype(np.float32)
    matrix=coo.tocsr()
    matrix.eliminate_zeros()
    U,s,Vt=randomized_svd(matrix,n_components=40,n_iter=4,random_state=2026)
    def norm(e):
        e=e*np.sqrt(s)
        return np.ascontiguousarray(e / np.maximum(1e-8,np.linalg.norm(e,axis=1,keepdims=True)),dtype=np.float32)
    print("svd ready",matrix.nnz,flush=True)
    return norm(U),norm(Vt.T),qidf,tidf

def transform(lib,emb,split):
    n=len(np.load(CACHE/f"g_{split}.npy",mmap_mode="r"))
    path=CACHE/f"latent_{split}.partial.npy"
    result=np.lib.format.open_memmap(path,mode="w+",dtype=np.float32,shape=(n,len(NAMES)))
    i=0
    for d in data(split):
        q=row_words(d["query"],lib,QW)
        t=row_words(d["title"],lib,TW)
        lib.similarities(q,QW,t,TW,len(d),*emb,result[i:i+len(d)])
        i+=len(d)
    assert i==n
    result.flush()
    del result
    path.rename(CACHE/f"latent_{split}.npy")
    print(split,n,flush=True)

if __name__=="__main__":
    CACHE.mkdir(exist_ok=True)
    (CACHE/"latent_names.json").write_text(json.dumps(["latent_"+k for k in NAMES]))
    lib=load_kernel()
    emb=fit(lib)
    for split in ("train","test"):
        transform(lib,emb,split)
