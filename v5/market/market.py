"""Cross-fit text-based market prices by item, then estimate incremental ranking effects."""
import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import time
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import standardize_by_query

def read(folder,name):return np.load(folder/(name+'.npy'),mmap_mode='r')
def ptr(x):return np.ascontiguousarray(x,dtype='int32')
def flt(x):return np.ascontiguousarray(x,dtype='float32')
def parts(g):
    starts=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
    return starts,np.diff(np.r_[starts,len(g)])
def idcgs(g,y):
    s,n=parts(g);d=np.r_[0,np.cumsum(1/np.log2(2+np.arange(10)))]
    pos=np.add.reduceat((y>0).astype('int32'),s); contacts=np.add.reduceat((y==3).astype('int32'),s)
    return np.repeat(d[pos.clip(max=10)]+2*d[contacts.clip(max=10)],n)
def keys(root,part,idx):
    # Input item hashes, independent of price or relevance labels.
    cache=HERE/('fold2_keys' if root.name=='fold2' else 'keys');cache.mkdir(exist_ok=True)
    file=cache/(part+'.npy')
    if not file.exists():
        a=[]
        for d in pd.read_csv(root/'data'/(part+'.csv.gz'),usecols=['item_id'],chunksize=100000):
            a.append(pd.util.hash_pandas_object(d.item_id,index=False).to_numpy())
        np.save(file,np.concatenate(a))
    return np.load(file,mmap_mode='r')[idx]
def prices(root,src,dst,part):
    cp=root/'cache';vc=root/'nn_cache';names=json.loads((cp/'names.json').read_text())
    def col(k):return np.concatenate([read(cp,'X_train')[src,names.index(k)],read(cp,'X_'+part)[dst,names.index(k)]])
    def ids(k):return ptr(np.r_[read(vc,'train_'+k)[src],read(vc,part+'_'+k)[dst]])
    ti=ids('title');qi=ids('query')
    tt=read(vc,'title_words');qt=read(vc,'query_words')
    cat=ptr(col('category'));loc=ptr(col('location_id'));price=flt(np.log1p(np.maximum(col('price'),0)))
    allkeys=np.concatenate([keys(root,'train',src),keys(root,part,dst)])
    folds=ptr(allkeys & 1);nfit=len(src);nall=len(price)
    ids,inv,counts=np.unique(allkeys[:nfit],return_inverse=True,return_counts=True)
    rweight=flt(1/np.sqrt(counts[inv]));del inv,counts,ids
    order=ptr(np.random.default_rng(905).permutation(nfit))
    pred=np.full(nall,np.nan,dtype='float32');scale=pred.copy()
    so=HERE/'price.so'
    subprocess.run(['g++','-O3','-march=native','-std=c++17','-fPIC','-shared',str(HERE/'price.cpp'),'-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so));i32=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS');f32=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
    lib.market_price.argtypes=[ctypes.c_int]*5+[i32]*8+[f32]*4;lib.market_price.restype=None
    for fold in [0,1]:
        assert not np.any(np.isin(allkeys[folds==fold][::159],allkeys[:nfit][folds[:nfit]!=fold]))
        lib.market_price(nfit,nall,tt.shape[1],qt.shape[1],fold,ti,qi,tt,qt,cat,loc,folds,order,price,rweight,pred,scale)
        print('finished held-out price fold',fold,flush=True)
    assert np.isfinite(pred).all() and np.isfinite(scale).all()
    return pred,scale

def prior(cache,src,g,y,idcg):
    names=json.loads((cache/'names.json').read_text())
    core=read(cache,'X_train')[src]
    mats=[core,read(cache,'relative_train')[src],read(cache,'text_train')[src,8:24],
          read(cache,'context_train')[src],read(cache,'latent_train')[src]]
    X=np.column_stack(mats);del mats
    cats=[names.index('category'),names.index('location_id')]
    out=np.empty(len(y),dtype='float32')
    hp=dict(objective='cross_entropy',learning_rate=.065,num_leaves=21,min_data_in_leaf=280,
            lambda_l2=14,max_bin=95,num_threads=1,verbosity=-1,feature_fraction=.83,seed=4231,
            force_col_wise=True,feature_pre_filter=False)
    for k in range(2):
        test=(g%2)==k
        ds=lgb.Dataset(X[~test],label=y[~test]/3,weight=1/idcg[~test],categorical_feature=cats,params=hp)
        tree=lgb.train(hp,ds,num_boost_round=80)
        out[test]=np.log(tree.predict(X[test],num_threads=1).clip(.0001,.99))
        del tree,ds
    return out

def basis(cache,part,ix,g,fair,scale):
    x=read(cache,'X_'+part)[ix];names=json.loads((cache/'names.json').read_text())
    def col(k):return x[:,names.index(k)]
    actual=np.log1p(col('price').clip(min=0))
    budget=np.log1p(col('user_logcat_median_view_price_7d').clip(min=0))
    residual=(actual-fair).clip(-5,5)
    z=(residual/(scale+.15)).clip(-5,5)
    rank_fair=pd.Series(fair).groupby(g,sort=False).rank(pct=True).to_numpy(dtype='float32')-.5
    rank_res=pd.Series(residual).groupby(g,sort=False).rank(pct=True).to_numpy(dtype='float32')-.5
    group_mu=pd.Series(fair).groupby(g,sort=False).transform('median').to_numpy()
    relative=(fair-group_mu).clip(-4,4)
    closeness=(abs(fair-budget)-abs(actual-budget)).clip(-4,4)
    off=col('price_z').clip(-3,3);age=col('item_age_days_pct')-.5
    p=col('pctr_pct')-.5
    level=(fair-8).clip(-5,5)/3
    err=scale.clip(.2,2)
    a=[residual,abs(residual),z,abs(z),np.exp(-abs(z)),rank_res,rank_res**2,
       rank_fair,rank_fair**2,relative,abs(relative),err,err*rank_res,level,
       (z+2).clip(-2,0),(z+1).clip(-2,0),(z-1).clip(0,2),(z-2).clip(0,2),
       (residual*level).clip(-5,5),z*p,z*age,rank_res*off,rank_res*rank_fair,
       np.nan_to_num(closeness),np.nan_to_num((fair-budget).clip(-4,4)),
       np.nan_to_num(closeness*rank_res),np.isfinite(budget)*z,
       col('seen_item')*z,col('seen_item')*rank_fair,rank_fair*p]
    for c in [27,10,20,19,101,39,29,30]:
        cc=(col('category')==c)
        a.extend([cc*z,cc*abs(z),cc*rank_fair,cc*rank_res])
    return flt(np.nan_to_num(np.column_stack(a)))
def fit_adjustment(X,g,raw,init):
    s,n=parts(g);mass=np.add.reduceat(raw,s);tot=np.repeat(mass,n)
    def loss(w):
        logits=init+X@flt(w)
        logits-=np.repeat(np.maximum.reduceat(logits,s),n)
        e=np.exp(logits);z=np.add.reduceat(e,s);p=e/np.repeat(z,n)
        value=np.dot(mass,np.log(z))-np.dot(raw,logits)+.5*90*np.dot(w,w)
        grad=X.T@(tot*p-raw).astype('float32')+90*w
        return float(value),grad.astype('float64')
    return flt(minimize(loss,np.zeros(X.shape[1]),method='L-BFGS-B',jac=True,options={'ftol':1e-8,'maxiter':80}).x)
def run(mode):
    clock=time.monotonic();root=ROOT/'fold2' if mode=='early' else ROOT
    cp=root/'cache';days=read(cp,'day_train')
    if mode=='valid':
        src=np.flatnonzero(days<3); dst=np.flatnonzero(days>=3);part='train'
    else:
        src=np.arange(len(days)); part='test';dst=np.arange(len(read(cp,'g_test')))
    ffile=HERE/('market_values_'+mode+'.npy')
    if not ffile.exists():
        pred,scale=prices(root,src,dst,part)
        np.save(ffile,np.column_stack([pred,scale]))
    else:pred,scale=np.load(ffile,mmap_mode='r').T
    n=len(src);price=np.log1p(read(cp,'X_train')[src,1].clip(min=0))
    mae=float(np.mean(abs(price-pred[:n])));r2=float(1-np.mean((price-pred[:n])**2)/np.var(price))
    print('OOF price log-MAE',mae,'R2',r2,'time',time.monotonic()-clock,flush=True)
    g=read(cp,'g_train')[src];y=read(cp,'y_train')[src];idcg=idcgs(g,y)
    active=np.flatnonzero(idcg>0)
    trainrows=src[active]
    prior_oof=prior(cp,trainrows,g[active],y[active],idcg[active])
    X=basis(cp,'train',trainrows,g[active],pred[active],scale[active])
    w=fit_adjustment(X,g[active],y[active]/idcg[active],prior_oof.astype('float64'))
    del X
    gg=read(cp,'g_'+part)[dst]
    mat=basis(cp,part,dst,gg,pred[n:],scale[n:]);delta=2*(mat@w)
    np.save(HERE/('correction_'+mode+'.npy'),delta)
    incumbent=read(ROOT/'v3','final_'+mode)
    np.save(HERE/('pred_'+mode+'.npy'),flt(standardize_by_query(gg,incumbent)+delta))
    if mode=='valid':
        day3=days[dst]==3
        for k in range(5):
            base=read(ROOT/'v3'/'selection'/'shortlist','inc_fold'+str(k))
            np.save(HERE/('pred_fold'+str(k)+'.npy'),flt(standardize_by_query(gg[day3],base)+delta[day3]))
    report=dict(price_log_mae_oof=mae,price_log_r2_oof=r2,delta_sd=float(np.std(delta)),train_n=len(src),
                ranking_n=len(trainrows),output_n=len(dst),seconds=time.monotonic()-clock)
    print(report,flush=True);(HERE/('stats_'+mode+'.json')).write_text(json.dumps(report))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['valid','early','test'])
    args=parser.parse_args();run(args.mode)
