"""Locally score Russian query/title relevance with a fixed Navec embedding model."""
import ctypes
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.request import urlopen
import shutil
import numpy as np
import pandas as pd
from navec import Navec
import pymorphy3

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CACHE=ROOT/'cache'
MODEL=HERE/'models'/'navec_hudlit.tar'
URL='https://storage.yandexcloud.net/natasha-navec/packs/navec_hudlit_v1_12B_500K_300d_100q.tar'
SHA256='0a89ec8198d0ae9ee3bbb31bbf2c0115bf033e56a337b74d6ca1fe5623165446'
RAW=['pool_cosine','query_maxsim','title_maxsim','best_pair','worst_query_term',
     'unmatched_query_maxsim','title_first','query_coverage','title_coverage']
NAMES=['navec_'+f for f in RAW+['pool_pct','maxsim_pct','pool_z','maxsim_z']]
TOKEN=re.compile(r'[а-яёa-z]+|\d+',re.I)
STOP=set('в во на и да со с за от из к ко до для под на по без или не о об как я у при г шт р a an the of for'.split())

def native():
    source=HERE/'pretrained.cpp'
    target=HERE/'pretrained_kernel.so'
    if not target.exists() or source.stat().st_mtime>target.stat().st_mtime:
        subprocess.run(['g++','-O3','-ffast-math','-march=native','-std=c++17','-shared','-fPIC',str(source),'-o',str(target)],check=True)
    lib=ctypes.CDLL(str(target))
    integer=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    real=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
    lib.project.argtypes=[ctypes.c_int]*2+[integer]+[real]*3
    lib.compare.argtypes=[ctypes.c_int]*3+[integer]*4+[real]*5+[ctypes.c_int]
    return lib

class Encoder:
    def __init__(self):
        if not MODEL.exists():
            MODEL.parent.mkdir(exist_ok=True)
            with urlopen(URL) as source, MODEL.open('wb') as dest:
                shutil.copyfileobj(source,dest)
        with MODEL.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=SHA256:
                raise ValueError('Navec archive checksum mismatch')
        self.model=Navec.load(str(MODEL))
        self.morph=pymorphy3.MorphAnalyzer()
        self.vocab=self.model.vocab.word_ids
        # Lazily materialized wordform + lemma vectors. Only written pages count
        # toward the working set, independently of number of candidate pairs.
        self.vec=np.empty((520000,300),dtype=np.float32)
        self.weight=np.empty(520000,dtype=np.float32)
        self.ids={}
        self.lib=native()

    @lru_cache(maxsize=400000)
    def word(self,w):
        w=w.lower().replace('ё','е')
        if w in STOP:
            return 0
        direct=self.vocab.get(w)
        lemma=None
        if w[0]>='а' and len(w)>2:
            lemma=self.morph.parse(w)[0].normal_form.replace('ё','е')
        base=self.vocab.get(lemma) if lemma else None
        if direct is None and base is None:
            return -1
        key=(direct,base) if direct!=base else (direct,None)
        wid=self.ids.get(key)
        if wid:
            return wid
        wid=len(self.ids)+1
        parts=[x for x in key if x is not None]
        v=self.model.pq[parts[0]].copy()
        v/=max(np.linalg.norm(v),1e-10)
        if len(parts)==2:
            b=self.model.pq[parts[1]]
            v+=0.7*b/max(np.linalg.norm(b),1e-10)
            v/=max(np.linalg.norm(v),1e-10)
        self.vec[wid]=v
        count=max(self.model.vocab.counts[x] for x in parts)
        self.weight[wid]=np.clip(np.log(12e9/max(count,1)),4,16)-3
        self.ids[key]=wid
        return wid

    @lru_cache(maxsize=75000)
    def tokenize(self,s,width):
        words=(self.word(w) for w in TOKEN.findall(s))
        return tuple(j for j in words if j)[:width]

    def docs(self,s,width):
        idx,unique=pd.factorize(s,sort=False)
        ids=np.zeros((len(unique),width),dtype=np.int32)
        for i,x in enumerate(unique):
            row=self.tokenize(x,width)
            ids[i,:len(row)]=row
        pool=np.empty((len(unique),300),dtype=np.float32)
        self.lib.project(len(unique),width,ids,self.vec,self.weight,pool)
        return idx.astype(np.int32),ids,pool

def build(split,enc):
    g=np.load(CACHE/f'g_{split}.npy',mmap_mode='r')
    shape=(len(g),len(NAMES))
    partial=CACHE/f'pretrained_{split}.partial.npy'
    mat=np.lib.format.open_memmap(partial,mode='w+',dtype='float32',shape=shape)
    offset=0
    for df in pd.read_csv(ROOT/'data'/f'{split}.csv.gz',usecols=['query','title'],dtype=str,keep_default_na=False,chunksize=50000):
        qi,q,qp=enc.docs(df['query'],9)
        ti,t,tp=enc.docs(df['title'],16)
        n=len(qi)
        enc.lib.compare(n,q.shape[1],t.shape[1],qi,ti,q,t,qp,tp,enc.vec,enc.weight,mat[offset:offset+n],shape[1])
        offset+=n
        if offset%500000==0:
            print(split,offset,'surface/lemma vectors',len(enc.ids),flush=True)
    assert offset==len(g)
    for j in range(2):
        s=pd.Series(mat[:,j])
        groups=s.groupby(g,sort=False)
        mat[:,9+j]=groups.rank(method='average',pct=True)
        mean=groups.transform('mean').to_numpy()
        sd=groups.transform('std',ddof=0).to_numpy()
        mat[:,11+j]=(s.to_numpy()-mean)/np.maximum(sd,1e-6)
    assert np.isfinite(mat).all()
    print(split,shape,np.mean(mat[:100000],axis=0),flush=True)
    mat.flush()
    del mat
    partial.replace(CACHE/f'pretrained_{split}.npy')

def export_fold2():
    train=np.load(CACHE/'pretrained_train.npy',mmap_mode='r')
    day=np.load(CACHE/'day_train.npy',mmap_mode='r')
    fold=ROOT/'fold2'/'cache'
    fold.mkdir(parents=True,exist_ok=True)
    (fold/'pretrained_names.json').write_text(json.dumps(NAMES))
    for part,mask in [('train',day<2),('test',day==2)]:
        path=fold/f'pretrained_{part}.partial.npy'
        np.save(path,train[mask])
        path.replace(fold/f'pretrained_{part}.npy')

if __name__=='__main__':
    enc=Encoder()
    (CACHE/'pretrained_names.json').write_text(json.dumps(NAMES))
    build('train',enc)
    export_fold2()
    build('test',enc)
