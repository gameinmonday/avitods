"""Fit an action-supervised log-linear residual on frozen joint RuBERT features."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import json
from pathlib import Path
import pickle
import sys
import time
import numpy as np
from scipy.optimize import minimize
import lightgbm as lgb

V3=Path(__file__).resolve().parent
ROOT=V3.parent
DEST=V3/'rubert'
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG,standardize_by_query

def load(stem,folder=None):
    return np.load((folder or ROOT/'cache')/(stem+'.npy'),mmap_mode='r')

def nuisance_inputs(rows):
    vals=[]
    for block in ['X','text','relative','pretrained','context','latent']:
        arr=load(block+'_train')
        vals.append(arr[rows])
    return np.column_stack(vals)

def oof_scores(rows,group,gain,query_weight):
    """Estimate a tabular+lexical offset with unseen-query predictions."""
    X=nuisance_inputs(rows)
    folds=np.remainder(group.astype(np.int64)*2654435761 % 2147483647,3)
    pred=np.empty(len(rows),dtype=np.float32)
    for k in range(3):
        model=lgb.LGBMRegressor(n_estimators=90,learning_rate=.044,num_leaves=13,
              min_child_samples=220,reg_lambda=4,max_bin=63,random_state=102,objective='cross_entropy',verbosity=-1,n_jobs=1)
        train=folds!=k
        model.fit(X[train],gain[train]/3,sample_weight=query_weight[train])
        pred[~train]=model.predict(X[~train],raw_score=True)
    return pred

def query_weights(rows):
    group=load('g_train')
    all_y=load('y_train')
    active=np.unique(group[rows])
    allowed=np.isin(group,active)
    g,y=group[allowed],all_y[allowed]
    n3=np.bincount(g,weights=(y==3)).astype(int)
    n1=np.bincount(g,weights=(y==1)).astype(int)
    disc=np.r_[0,np.cumsum(1/np.log2(2+np.arange(10)))]
    ideal=2*disc[n3.clip(max=10)]+disc[(n1+n3).clip(max=10)]
    return (1/np.maximum(ideal[group[rows]],1)).astype('float32')

def chunk_transform(raw,idx,m,sd,projection):
    X=np.asarray(raw[idx],dtype='float32')
    X-=m
    X/=sd
    np.clip(X,-5,5,out=X)
    # Fixed nonlinear features retain a small-capacity semantic interaction head.
    nonlinear=np.tanh(X@projection)
    return np.column_stack([X,nonlinear])

def fit(stage,max_day):
    rows=np.load(DEST/(stage+'_rows.npy'))
    days=load('day_train')[rows]
    train=days<max_day
    rows_tr=rows[train]
    group=load('g_train')[rows_tr]
    gain=load('y_train')[rows_tr].astype('float32')
    wt=query_weights(rows_tr)
    offsets=oof_scores(rows_tr,group,gain,wt)
    raw=load(stage+'_vectors',DEST)
    ix=load(stage+'_inverse',DEST)[train]
    sampleidx=np.random.default_rng(42).choice(ix,min(16000,len(ix)),replace=False)
    sample=raw[sampleidx].astype('float32')
    mean=sample.mean(axis=0)
    scale=np.maximum(sample.std(axis=0),.0005)
    projection=np.random.default_rng(789).normal(scale=1/np.sqrt(raw.shape[1]),size=(raw.shape[1],64)).astype('float32')
    U=np.empty((len(ix),len(mean)+projection.shape[1]),dtype='float32')
    for start in range(0,len(ix),6000):
        U[start:start+6000]=chunk_transform(raw,ix[start:start+6000],mean,scale,projection)
    starts=np.r_[0,np.flatnonzero(group[1:]!=group[:-1])+1]
    rep=np.diff(np.r_[starts,len(group)])
    weighted=gain*wt
    mass=np.add.reduceat(weighted,starts)
    norm=max(float(mass.sum()),1.)
    repeat_mass=np.repeat(mass,rep)
    lam=.75
    def objective(b):
        scores=offsets+(U@b.astype('float32'))
        peak=np.maximum.reduceat(scores,starts)
        rel=scores-np.repeat(peak,rep)
        exp=np.exp(rel)
        totals=np.add.reduceat(exp,starts)
        loss=np.dot(mass,np.log(totals))-np.dot(weighted,rel)
        diff=(repeat_mass*exp/np.repeat(totals,rep)-weighted)/norm
        return float(loss)/norm+lam*.5*np.dot(b,b), (U.T@diff).astype('float64')+lam*b
    fitres=minimize(objective,np.zeros(U.shape[1]),method='L-BFGS-B',jac=True,
                    options={'maxiter':55,'ftol':1e-8,'gtol':3e-5,'maxls':16})
    print('head fit',len(rows_tr),'rows',len(mass),'queries',np.sum(mass>0),'retained actions',int(np.sum(gain>0)),
          'iter',fitres.nit,'status',fitres.message,flush=True)
    return mean,scale,projection,fitres.x.astype('float32')

def predict(model,stage,subset=None):
    rows=np.load(DEST/(stage+'_rows.npy'))
    part='test' if stage=='test' else 'train'
    g=load('g_'+part)
    ix=load(stage+'_inverse',DEST)
    R=load(stage+'_vectors',DEST)
    if subset is not None:
        selected=subset[rows]
        rows=rows[selected]
        ix=ix[selected]
    m,sd,P,b=model
    residual=np.empty(len(ix),dtype='float32')
    for start in range(0,len(ix),6000):
        residual[start:start+6000]=chunk_transform(R,ix[start:start+6000],m,sd,P)@b
    groups=g[rows]
    starts=np.r_[0,np.flatnonzero(groups[1:]!=groups[:-1])+1]
    rep=np.diff(np.r_[starts,len(groups)])
    residual-=np.repeat(np.add.reduceat(residual,starts)/rep,rep)
    out=np.zeros(len(g),dtype=np.float32)
    out[rows]=residual
    return out

def pilot():
    model=fit('pilot',3)
    with (DEST/'pilot_head.pkl').open('wb') as f:pickle.dump(model,f)
    day=load('day_train')
    score=predict(model,'pilot',day==3)[load('valid_mask')]
    np.save(DEST/'candidate_pilot_valid.npy',score)
    g=load('g_train')[day==3]
    item=load('item_train')[day==3]
    y=load('y_train')[day==3]
    metric=PreparedNDCG(g,item,y)
    is3=day[load('valid_mask')]==3
    baseline=np.load(V3/'baseline_valid.npy')[is3]
    candidate=standardize_by_query(g,score[is3])
    anchor=standardize_by_query(g,baseline)
    raw=metric.mean(anchor)
    print('day3 non-crossfit descriptive reference',raw)
    summary={}
    for weight in [0,.05,.1,.2,.35,.5]:
        value=metric.mean((1-weight)*anchor+weight*candidate)
        summary[str(weight)]=value
    print(summary)
    (DEST/'pilot_day3.json').write_text(json.dumps({'reference':raw,'ndcg_by_candidate_weight':summary},indent=2))

if __name__=='__main__':
    pilot()
