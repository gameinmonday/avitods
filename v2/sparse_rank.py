"""Fit an IDCG-weighted conditional choice model over hashed lexical interactions."""
import os
for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable]="1"
import argparse
import ctypes as c
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy import sparse
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, blend_scores, group_starts, standardize_by_query

D=16384+524288
CHUNK=16000

def native():
    so=HERE/"sparse_features.so"
    src=HERE/"sparse_features.cpp"
    if not so.exists() or so.stat().st_mtime<src.stat().st_mtime:
        subprocess.run(["g++","-O3","-shared","-fPIC","-std=c++17",str(src),"-o",str(so)],check=True)
    lib=c.CDLL(str(so))
    i32=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    f32=np.ctypeslib.ndpointer(np.float32,flags="C_CONTIGUOUS")
    lib.encode.argtypes=[i32,i32,i32,i32,i32,c.c_int,c.c_int,i32,i32,f32]
    lib.encode.restype=c.c_int
    return lib

class Rows:
    def __init__(self,root,part):
        self.cache=root/"cache"
        self.part=part
        def read(base,name):return np.load(base/(name+".npy"),mmap_mode="r")
        words=root/"nn_cache"
        self.qids=read(words,part+"_query")
        self.tids=read(words,part+"_title")
        self.qtable=read(words,"query_words")
        self.ttable=read(words,"title_words")
        self.features=self.arr("X")
        self.text=self.arr("text")
        self.relative=self.arr("relative")
        self.context=self.arr("context")
        self.latent=self.arr("latent")
        self.groups=self.arr("g")
        self.days=self.arr("day")
    def arr(self,kind):return np.load(self.cache/(kind+"_"+self.part+".npy"),mmap_mode="r")
    def blocks(self,lib,subset):
        for start in range(0,len(subset),CHUNK):
            ix=subset[start:start+CHUNK]
            x=self.features[ix]
            text=self.text[ix]
            def bucket(values,thresholds):
                col=np.searchsorted(thresholds,values)
                col[~np.isfinite(values)]=len(thresholds)+1
                return col
            quant=[.15,.35,.55,.72,.85,.94,.98]
            col=[
                bucket(x[:,16],quant),bucket(x[:,17],[-1.5,-1,-.5,0,.4,.8,1.3,1.8,2.4]),
                bucket(x[:,23],quant),bucket(x[:,1],[150,500,1300,3000,7500,17000,40000,120000,750000]),
                bucket(x[:,28],quant),bucket(x[:,2],[2,10,30,90,200,500,1500]),
                bucket(x[:,14],[-1.8,-1,-.45,-.08,.08,.45,1.1,2.3]),
                bucket(text[:,11],[.01,.22,.46,.64,.82,.96,.999]),bucket(text[:,22],[.08,.15,.25,.38,.55,.8]),
                bucket(self.relative[ix,0],quant),bucket(self.latent[ix,1],[.02,.16,.34,.52,.7,.84,.93]),
                bucket(x[:,35],[.02,.07,.15,.32,.6,.87,.999]),
                bucket(x[:,9],[.1,1.5,3.5]),bucket(x[:,22],[.15,.3,.5,.68,.82,.94,.999]),
                bucket(self.context[ix,0],[.06,.12,.19,.3,.45,.65]),
                bucket(x[:,0],[.025,.045,.075,.12,.18,.27,.39,.56]),
                bucket(x[:,43],[-1.75,-.8,-.25,-.01,.01,.25,.8,1.75]),
            ]
            bins=np.ascontiguousarray(np.column_stack(col),dtype=np.int32)
            category=x[:,3].copy().astype(np.int32)
            qids=np.ascontiguousarray(self.qids[ix],dtype=np.int32)
            q=np.ascontiguousarray(self.qtable[qids])
            t=np.ascontiguousarray(self.ttable[self.tids[ix]])
            ptr=np.empty(len(ix)+1,np.int32)
            # 2K+3 tabular + 7T lexical + Q*(9+T) + 8 exact-query features.
            bound=(2*bins.shape[1]+3)+7*12+8*(9+12)+8
            idx=np.empty(bound*len(ix),np.int32)
            values=np.empty(len(idx),np.float32)
            n=lib.encode(q,t,qids,bins,category,len(ix),bins.shape[1],ptr,idx,values)
            assert n==ptr[-1] and n<=len(idx)
            yield sparse.csr_matrix((values[:n],idx[:n],ptr),shape=(len(ix),D))

def pack_train(rows,lib,ix):
    # Allocate the contiguous CSR buffer once using chunk nnz counts. Keep chunks
    # compact before packing, so oversized scratch buffers never accumulate.
    blocks=[]
    for block in rows.blocks(lib,ix):
        blocks.append(sparse.csr_matrix((block.data.copy(),block.indices.copy(),block.indptr.copy()),shape=block.shape))
    X=sparse.vstack(blocks,format="csr")
    return X

def training(root,lib,days):
    rows=Rows(root,"train");y=rows.arr("y")
    begins=group_starts(rows.groups)
    act=np.add.reduceat(y,begins,dtype=np.int32)>0
    use=(rows.days[begins]<=days)&act
    ix=np.flatnonzero(np.repeat(use,np.diff(np.r_[begins,len(y)])))
    target=y[ix].astype(np.float32)
    starts=group_starts(rows.groups[ix])
    sizes=np.diff(np.r_[starts,len(ix)])
    gain=ideal_gain(target,starts)
    gain=np.repeat(gain,sizes)
    target/=gain
    mass=np.add.reduceat(target,starts)
    uniform=np.repeat(mass/sizes,sizes).astype(np.float32)
    X=pack_train(rows,lib,ix)
    diagonal=np.zeros(D,np.float32)
    for i in range(0,len(ix),CHUNK):
        block=X[i:i+CHUNK]
        block.data **= 2
        diagonal += block.T @ uniform[i:i+CHUNK]
    print("train",days,X.shape,X.nnz,flush=True)
    return X,starts,sizes,target,mass,diagonal

def ideal_gain(y,starts):
    counts=np.add.reduceat(y>0,starts,dtype=np.int32)
    contacts=np.add.reduceat(y==3,starts,dtype=np.int32)
    cum=np.r_[0,np.cumsum(1/np.log2(2+np.arange(10)))]
    return (cum[counts.clip(max=10)]+2*cum[contacts.clip(max=10)]).astype(np.float32)

def fit(state,lam):
    X,starts,sizes,target,mass,diag=state
    # The tabular bins calibrate the offset. Lexical coefficients have a more
    # conservative Gaussian prior to shrink rarely seen word interactions.
    ridge=np.full(D,lam,np.float32)
    ridge[:16384]=3.
    scale=1/np.sqrt(ridge+diag)
    mass_row=np.repeat(mass,sizes)
    def objective(z):
        w=z.astype(np.float32)*scale
        logits=X @ w
        mx=np.maximum.reduceat(logits,starts)
        exp=np.exp(logits-np.repeat(mx,sizes))
        denom=np.add.reduceat(exp,starts)
        residual=mass_row*exp/np.repeat(denom,sizes)-target
        loss=mass.astype(float) @ (np.log(denom)+mx)-target.astype(float) @ logits + .5*np.dot(ridge*w,w)
        grad=scale*(X.T @ residual+ridge*w)
        return loss,grad.astype(float)
    opt=minimize(objective,np.zeros(D),jac=True,method="L-BFGS-B",options=dict(maxiter=45,maxcor=5,ftol=1.5e-7,gtol=.008))
    print("fit",lam,opt.nit,round(opt.fun,2),flush=True)
    return opt.x.astype(np.float32)*scale

def predict(rows,lib,ix,weights):
    W=np.ascontiguousarray(np.stack(weights,axis=1))
    # Keep both the complete logit and the lexical residual above tabular bins.
    R=W.copy();R[:16384]=0
    combined=np.ascontiguousarray(np.column_stack([W,R]))
    result=np.empty((len(ix),combined.shape[1]),np.float32)
    i=0
    for block in rows.blocks(lib,ix):
        result[i:i+block.shape[0]]=block @ combined
        i+=block.shape[0]
    return result

def run():
    lib=native()
    rows=Rows(ROOT,"train")
    valid=np.flatnonzero(rows.days>=3)
    tune=rows.days[valid]==3
    meta=rows.cache
    def load(name):return np.load(meta/(name+".npy"),mmap_mode="r")
    g=rows.groups[valid][tune]
    metric=PreparedNDCG(g,rows.arr("item")[valid][tune],rows.arr("y")[valid][tune])
    baseline=blend_scores(g,load("pred_boost_valid")[tune],load("pred_nn_valid")[tune],.6)
    baseline=standardize_by_query(g,baseline)
    lambdas=(12.,48.)
    state=training(ROOT,lib,2)
    weights=[fit(state,k) for k in lambdas]
    del state
    val=predict(rows,lib,valid,weights)
    scores={}
    best=(-1,None)
    for j in range(val.shape[1]):
        relative=standardize_by_query(g,val[tune,j])
        for frac in (.05,.12,.22,.35):
            ndcg=metric.mean((1-frac)*baseline+frac*relative)
            scores[f"{j}_{frac}"]=ndcg
            if ndcg>best[0]:best=(ndcg,(j,frac))
        print("day3",j,"standalone",metric.mean(relative),{k:v for k,v in scores.items() if k.startswith(str(j)+"_")},flush=True)
    j,frac=best[1]
    lam=lambdas[j%len(lambdas)]
    col=j//len(lambdas)
    np.save(HERE/"sparse_valid.npy",val[:,j])
    choice=dict(lambda_ridge=lam,lexical_residual=bool(col),mixture_weight=frac,day3=best[0],baseline=metric.mean(baseline),grid=scores)
    (HERE/"sparse_choice.json").write_text(json.dumps(choice,indent=2))
    print("selected",choice,flush=True)
    del rows,val
    for label in ("early","test"):
        refit(lib, label, choice)

def refit(lib, label, choice):
    root,days=(ROOT/"fold2",1) if label=="early" else (ROOT,4)
    state=training(root,lib,days)
    weights=fit(state,choice["lambda_ridge"])
    del state
    test=Rows(root,"test")
    predictions=predict(test,lib,np.arange(len(test.groups)),[weights])
    scores=predictions[:,int(choice["lexical_residual"])].copy()
    assert np.isfinite(scores).all()
    np.save(HERE/f"sparse_{label}.npy",scores)
    print(label,len(scores),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit",choices=["early","test"])
    options=parser.parse_args()
    if options.refit:
        refit(native(),options.refit,json.loads((HERE/"sparse_choice.json").read_text()))
    else:
        run()
