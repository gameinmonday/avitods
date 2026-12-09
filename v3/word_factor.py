"""IDCG-weighted query/title preference model with shared latent word factors."""
import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[var]="1"
import argparse
import ctypes as c
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from sklearn.utils.extmath import randomized_svd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, group_starts, standardize_by_query

D=33
K=13
SHRINK=(12.,48.)
SHARES=(.05,.125,.25)

def kernel():
    src=HERE/'word_factor.cpp'
    so=HERE/'word_factor.so'
    if not so.exists() or so.stat().st_mtime<src.stat().st_mtime:
        subprocess.run(["g++","-O3","-march=native","-ffast-math","-std=c++17","-fPIC","-shared",str(src),"-o",str(so)],check=True)
    lib=c.CDLL(str(so))
    fi=np.ctypeslib.ndpointer(np.float32,flags="C_CONTIGUOUS")
    ii=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    lib.factors.argtypes=[c.c_int,c.c_int,ii,ii,fi,fi,ii,fi,fi,ii,fi,fi,fi,fi,fi,fi,c.c_bool]
    lib.factors.restype=c.c_double
    return lib

class Source:
    def __init__(self,parent,part):
        cache=parent/'nn_cache'
        self.parent,self.part=parent,part
        def tokens(name):
            return np.load(cache/(name+".npy"),mmap_mode="r")
        self.vocab=int((cache/'vocab_size').read_text())
        self.tables=[tokens(f"{role}_words") for role in ("query","title")]
        self.ids=[tokens(f"{part}_{role}") for role in ("query","title")]
        self.group=self.a("g")
        self.day=self.a("day")
    def a(self,key):
        return np.load(self.parent/'cache'/f"{key}_{self.part}.npy",mmap_mode="r")
    def words(self,role,ix):
        return self.tables[role][self.ids[role][ix]]

def bag(tokens,vocab):
    ok=tokens>=2
    count=ok.sum(1).astype(np.int32)
    ptr=np.r_[np.int32(0),np.cumsum(count,dtype=np.int32)]
    vals=np.repeat(1/count.clip(min=1).astype(np.float32),count)
    return sparse.csr_matrix((vals,tokens[ok],ptr),shape=(len(tokens),vocab))

def factorize(source,ix):
    n=source.vocab
    C=sparse.csr_matrix((n,n),dtype=np.float32)
    for i in range(0,len(ix),60000):
        r=ix[i:i+60000]
        q,t=[bag(source.words(j,r),n) for j in (0,1)]
        C+=(q.T@t).tocsr()
    row=np.asarray(C.sum(1)).reshape(-1);col=np.asarray(C.sum(0)).reshape(-1)
    coo=C.tocoo()
    smooth=col**.75
    observed=coo.data
    pmi=np.log(np.maximum(1.,observed*smooth.sum()/(row[coo.row]*smooth[coo.col])))
    coo.data=(pmi*observed/(observed+1.5)).astype(np.float32)
    C=coo.tocsr();C.eliminate_zeros()
    U,s,Vt=randomized_svd(C,n_components=D-1,n_iter=4,random_state=381)
    result=[]
    for arr,freq in ((U,row),(Vt.T,col)):
        emb=arr*np.sqrt(s)
        emb=emb/np.maximum(np.linalg.norm(emb,axis=1,keepdims=True),1e-6)
        emb[freq==0]=0
        idf=np.log1p(freq.sum()/(1+freq)).clip(1,12)
        idf[:2]=0
        result.append((emb.astype(np.float32),idf.astype(np.float32)))
    return result

def vectors(source,j,ix,latent):
    emb,idf=latent
    tokens=source.words(j,ix)
    wt=idf[tokens]
    n=np.count_nonzero(wt,axis=1)
    wt/=np.maximum(1.,np.sum(wt,axis=1,keepdims=True))
    out=np.ones((len(ix),D),np.float32)
    for start in range(0,len(ix),15000):
        r=slice(start,start+15000)
        pooled=np.einsum("nt,ntd->nd",wt[r],emb[tokens[r]])
        pooled/=np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True),1e-6)
        # Keep a bounded scale and leave the last coordinate as a constant.
        out[r,:-1]=pooled*np.sqrt(D-1)
    return tokens,np.ascontiguousarray(wt*np.sqrt(n[:,None]),dtype=np.float32),out

def bins(source,ix):
    arr=np.empty((len(ix),K),np.int32)
    pctr=np.empty(len(ix),np.float32)
    def take(outcol,x,threshold):
        v=np.searchsorted(threshold,x)
        v[~np.isfinite(x)]=len(threshold)+1
        return outcol*16+v
    for start in range(0,len(ix),45000):
        r=slice(start,start+45000)
        ids=ix[r]
        x=source.a("X")[ids]
        text=source.a("text")[ids]
        pct=[.15,.35,.55,.72,.85,.94,.98]
        levels=[
            (x[:,16],pct),(x[:,17],[-1.5,-1,-.5,0,.4,.8,1.3,1.8,2.4]),(x[:,23],pct),
            (x[:,1],[150,500,1300,3000,7500,17000,40000,120000,750000]),
            (x[:,28],pct),(x[:,2],[2,10,30,90,200,500,1500]),
            (x[:,14],[-1.8,-1,-.45,-.08,.08,.45,1.1,2.3]),
            (text[:,11],[.01,.22,.46,.64,.82,.96,.999]),(text[:,22],[.08,.15,.25,.38,.55,.8]),
            (source.a("relative")[ids,0],pct),(x[:,35],[.02,.07,.15,.32,.6,.87,.999]),
            (x[:,9],[.1,1.5,3.5]),(x[:,0],[.025,.045,.075,.12,.18,.27,.39,.56]),
        ]
        for k,(values,threshold) in enumerate(levels):arr[r,k]=take(k,values,threshold)
        pctr[r]=.32*np.nan_to_num(x[:,17]).clip(-4,4)
    return arr,pctr

class Design:
    def __init__(self,src,ix,embedding,train):
        self.v=src.vocab
        g=src.group[ix]
        st=group_starts(g)
        self.ptr=np.r_[st,len(g)].astype(np.int32)
        self.q,self.qw,self.qvec=vectors(src,0,ix[st],embedding[0])
        self.t,self.tw,self.tvec=vectors(src,1,ix,embedding[1])
        self.b,self.pctr=bins(src,ix)
        self.y=np.zeros(len(ix),np.float32)
        self.diagonal=None
        if train:
            y=src.a('y')[ix]
            pos=np.add.reduceat(y>0,st,dtype=np.int32)
            contact=np.add.reduceat(y==3,st,dtype=np.int32)
            disc=np.r_[0,np.cumsum(1/np.log2(2+np.arange(10)))]
            idcg=disc[pos.clip(max=10)]+2*disc[contact.clip(max=10)]
            self.y=(y/np.repeat(idcg,np.diff(self.ptr))).astype(np.float32)
            qmass=np.add.reduceat(self.y,st)
            rmass=np.repeat(qmass/np.diff(self.ptr),np.diff(self.ptr))
            def activity(word,weight,imp):
                d=np.zeros(self.v,np.float32)
                for j in range(word.shape[1]):
                    d+=np.bincount(word[:,j],weights=weight[:,j]**2*imp,minlength=self.v).astype(np.float32)
                return d
            a=activity(self.q,self.qw,qmass)
            b=activity(self.t,self.tw,rmass)
            dense=np.zeros(K*16,np.float32)
            for j in range(K):
                dense+=np.bincount(self.b[:,j],weights=rmass,minlength=K*16).astype(np.float32)
            self.diagonal=np.r_[np.repeat(a*.16,D),np.repeat(b*.6,D),
                np.full(D*D,qmass.sum()*.15,np.float32),dense].astype(np.float32)
        self.s=np.empty(len(ix),np.float32)
        self.res=np.empty(len(ix),np.float32)
        self.ncoef=D*D+2*self.v*D+K*16
    def apply(self,lib,w,grad,fit):
        return lib.factors(self.v,len(self.ptr)-1,self.ptr,self.q,self.qw,self.qvec,
            self.t,self.tw,self.tvec,self.b,self.pctr,self.y,w,grad,self.s,self.res,fit)

def train(design,lib,lam):
    ridge=np.full(design.ncoef,lam,np.float32)
    ridge[-(D*D+K*16):-K*16]=lam*10
    ridge[-K*16:]=5.
    scale=1/np.sqrt(ridge+design.diagonal)
    grad=np.empty(design.ncoef,np.float32)
    def obj(z):
        w=z.astype(np.float32)*scale
        loss=design.apply(lib,w,grad,True)+.5*np.dot(ridge*w,w)
        return loss,((grad+ridge*w)*scale).astype(np.float64)
    opt=minimize(obj,np.zeros(design.ncoef),jac=True,method="L-BFGS-B",
        options=dict(maxiter=45,maxcor=4,ftol=1.5e-7,gtol=.012))
    print("fit",lam,opt.nit,round(opt.fun,2),flush=True)
    return opt.x.astype(np.float32)*scale

def build(stage,variants):
    lib=kernel();parent=ROOT/'fold2' if stage=='early' else ROOT
    source=Source(parent,'train')
    cutoff={'valid':2,'early':1,'test':4}[stage]
    fit=np.flatnonzero(source.day<=cutoff)
    embed=factorize(source,fit)
    gs=group_starts(source.group)
    active=(source.day[gs]<=cutoff)&(np.add.reduceat(source.a('y'),gs,dtype=np.int32)>0)
    ix=np.flatnonzero(np.repeat(active,np.diff(np.r_[gs,len(source.group)])))
    design=Design(source,ix,embed,True)
    coefficients=[train(design,lib,lam) for lam in variants]
    del design
    if stage=='valid':idx=np.flatnonzero(source.day>=3)
    else:
        source=Source(parent,'test')
        idx=np.arange(len(source.group))
    design=Design(source,idx,embed,False)
    result=[]
    for w in coefficients:
        design.apply(lib,w,np.empty(1,np.float32),False)
        result+=[design.s.copy(),design.res.copy()]
    return result

def valid():
    preds=build('valid',SHRINK)
    source=Source(ROOT,'train')
    vm=source.day>=3
    d3=source.day[vm]==3
    g=source.group[vm][d3]
    met=PreparedNDCG(g,source.a('item')[vm][d3],source.a('y')[vm][d3])
    anchor=np.load(HERE/'baseline_valid.npy',mmap_mode='r')
    base=standardize_by_query(g,anchor[d3])
    old=met.per_query(base)
    interest=met.ideal>0
    folds=np.empty(interest.sum(),int)
    folds[np.random.default_rng(374021).permutation(folds.size)]=np.arange(folds.size)%5
    grid={}
    for i,scores in enumerate(preds):
        z=standardize_by_query(g,scores[d3])
        for frac in SHARES:
            v=met.per_query((1-frac)*base+frac*z)
            grid[i,frac]=v[interest]
    means={k:v.mean() for k,v in grid.items()}
    best=max(means,key=means.get)
    ds=[]
    variants=[]
    for k in range(5):
        other=folds!=k
        anchor_file=HERE/"selection"/f"baseline_fold{k}.npy"
        fold_base=standardize_by_query(g,np.load(anchor_file,mmap_mode="r"))
        reference=met.per_query(fold_base)[interest]
        best_on_fit=-np.inf
        for variant,score in enumerate(preds):
            z=standardize_by_query(g,score[d3])
            for w in SHARES:
                values=met.per_query((1-w)*fold_base+w*z)[interest]
                fitmean=values[other].mean()
                if fitmean>best_on_fit:
                    best_on_fit=fitmean
                    winning_variant=variant
                    winning_share=w
                    winning_scores=values
        ds.append((winning_scores[~other]-reference[~other]).mean())
        variants.append(dict(ridge=SHRINK[winning_variant//2],residual=bool(winning_variant%2),share=winning_share))
        np.save(HERE/f"word_factor_fold{k}.npy",preds[winning_variant][d3])
    j,frac=best
    report=dict(ridge=SHRINK[j//2],residual=bool(j%2),weight=frac,
        d3_anchor=float(old[interest].mean()),d3_fit=means[best],
        crossfit_deltas=ds,fold_choices=variants,nfold_positive=int(np.sum(np.array(ds)>0)),
        grid={f"{k[0]}_{k[1]}":v for k,v in means.items()})
    print(report,flush=True)
    (HERE/'word_factor_choice.json').write_text(json.dumps(report,indent=2))
    np.save(HERE/'word_factor_valid.npy',preds[j])

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=["valid","early","test"])
    stage=ap.parse_args().stage
    if stage=="valid":valid()
    else:
        choice=json.loads((HERE/'word_factor_choice.json').read_text())
        pred=build(stage,[choice['ridge']])[int(choice['residual'])]
        assert np.isfinite(pred).all()
        np.save(HERE/f'word_factor_{stage}.npy',pred)
