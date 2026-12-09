"""Case-based ranking using whole historical searches and within-search kernel transfer."""
import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'v3'/'empirical'))
from posterior import proxy_inputs, fit_choice, ideal, grouped, softmax
sys.path.insert(0,str(ROOT))
from evaluate import standardize_by_query

K=24
def read(folder,name):return np.load(folder/(name+'.npy'),mmap_mode='r')
def ptr(x):return np.ascontiguousarray(x,dtype='int32')
def flt(x):return np.ascontiguousarray(x,dtype='float32')

def bitsets(table):
    n=len(table); result=np.zeros((n,2),dtype='uint64')
    for start in range(0,n,100000):
        val=table[start:start+100000].astype('uint64')
        hashed=(val*np.uint64(0x9E3779B185EBCA87)) >> np.uint64(57)
        for k in range(2):
            present=((hashed>>np.uint64(6))==k)&(val>1)
            mask=np.where(present,np.uint64(1)<<(hashed%np.uint64(64)),np.uint64(0))
            result[start:start+len(val),k]=np.bitwise_or.reduce(mask,axis=1)
    return result

def bags(table,ids,groups,starts,V):
    ngrp=len(starts); result=[]
    for a in range(0,ngrp,1200):
        b=min(ngrp,a+1200)
        first=starts[a];last=starts[b] if b<ngrp else len(groups)
        rows=table[ids[first:last]]
        ix, token=np.nonzero(rows>1)
        subset=groups[first:last][ix]-a
        matrix=sparse.csr_matrix((np.ones(len(ix),np.float32),(subset,rows[ix,token])),shape=(b-a,V))
        result.append(matrix)
    return sparse.vstack(result,format='csr')

def dataset(cache,vc,part,idx,tt,qt,V):
    srcg=read(cache,'g_'+part)[idx]
    start,lens=grouped(srcg)
    groups=np.repeat(np.arange(len(start),dtype='int32'),lens)
    title=ptr(read(vc,part+'_title')[idx]); query=ptr(read(vc,part+'_query')[idx[start]])
    tbag=bags(tt,title,groups,start,V)
    qbag=bags(qt,query,np.arange(len(start)),np.arange(len(start)),V)
    x=read(cache,'X_'+part);names=json.loads((cache/'names.json').read_text())
    def col(k):return x[idx,names.index(k)]
    get=lambda k: x[idx[start],names.index(k)]
    features=flt(np.column_stack([np.log1p(np.maximum(col('price'),0)),col('price_minus_median'),
              col('item_age_days_pct'),col('pctr_pct'),col('price_vs_user_logcat_median_7d'),col('seen_item')]))
    profile=flt(np.column_stack([get('price_group_median'),get('item_age_days_group_median'),
              np.nan_to_num(get('user_known')),np.log1p(np.nan_to_num(get('user_views_7d'))),np.log1p(get('user_logcat_median_view_price_7d'))]))
    return dict(title=title,query=query,T=tbag,Q=qbag,x=features,profile=profile,cat=ptr(get('category')),
                g=ptr(groups),starts=ptr(np.r_[start,len(idx)]))

def normalized(src,dst):
    seen=np.bincount(src.indices,minlength=src.shape[1])
    idf=np.log((len(src.indptr)+1)/(1+seen)).clip(.15,8).astype('float32')
    for mat in (src,dst):
        mat.data=np.log1p(mat.data)*idf[mat.indices];normalize(mat,copy=False)
    return src,dst

def neighbors(src,dst):
    # Return actual closest complete source searches under this multimodal distance.
    qs,qd=normalized(src['Q'],dst['Q']);ts,td=normalized(src['T'],dst['T'])
    n=len(dst['cat']);nei=np.full((n,K),-1,dtype='int32');sim=np.zeros((n,K),dtype='float32')
    for c in np.unique(dst['cat']):
        ids=np.flatnonzero(src['cat']==c);out=np.flatnonzero(dst['cat']==c)
        if not len(ids):continue
        qt=qs[ids].T;tt=ts[ids].T;sp=src['profile'][ids]
        num=min(K,len(ids))
        for a in range(0,len(out),128):
            ix=out[a:a+128];dp=dst['profile'][ix]
            qcos=(qd[ix]@qt).toarray()
            titlecos=(td[ix]@tt).toarray()
            # A broad search text match is more reliable when its inventory agrees.
            similarity=.55*qcos+.34*titlecos
            dist=.55*np.minimum(4,np.abs(dp[:,None,0]-sp[None,:,0]))+.15*np.minimum(4,np.abs(dp[:,None,1]-sp[None,:,1]))
            dist+=.1*np.abs(dp[:,None,2]-sp[None,:,2])
            dist+=.08*np.minimum(4,np.abs(dp[:,None,3]-sp[None,:,3]))
            budget=np.abs(dp[:,None,4]-sp[None,:,4])
            dist+=.12*np.minimum(4,np.nan_to_num(budget,nan=1.5))
            similarity+=.11*np.exp(-dist)
            top=np.argpartition(-similarity,num-1,axis=1)[:,:num]
            score=np.take_along_axis(similarity,top,axis=1)
            order=np.argsort(-score,axis=1,kind='stable')
            nei[ix,:num]=ids[np.take_along_axis(top,order,axis=1)]
            sim[ix,:num]=np.take_along_axis(score,order,axis=1)
    return nei,sim

def run(mode):
    clock=time.monotonic();root=ROOT/'fold2' if mode=='early' else ROOT
    cache=root/'cache';vc=root/'nn_cache';days=read(cache,'day_train')
    if mode=='valid':
        fit=np.flatnonzero(days<3); ix=np.flatnonzero(days>=3);part='train'
    else:
        fit=np.arange(len(days));part='test';ix=np.arange(len(read(cache,'g_test')))
    group=read(cache,'g_train')[fit];y=read(cache,'y_train')[fit];idcg=ideal(group,y)
    active=(idcg>0);gain=(y[active]/idcg[active]).astype('float32')
    # Only searches with an action contain a preference to transfer.
    fit=fit[active];group=group[active]
    A,B,_=proxy_inputs(cache,'train',fit);X=np.column_stack([A,B]);del A,B
    coef=fit_choice(X,group,gain,np.zeros(len(fit)),25)
    scores=X@coef;del X
    _,lens=grouped(group);start=np.r_[0,np.cumsum(lens)[:-1]]
    mass=np.add.reduceat(gain,start)
    expected=flt(np.repeat(mass,lens)*softmax(group,scores))
    # Preserve the expected choice mass with 14 deterministic quantile samples.
    # This reduces cost without sampling from held-out targets.
    p=expected.copy();expected[:]=0
    for s,n,total in zip(start,lens,mass):
        offsets=np.searchsorted(np.cumsum(p[s:s+n],dtype='float64')/total,(.5+np.arange(14))/14.)
        np.add.at(expected,s+offsets.clip(max=n-1),total/14)
    tt=read(vc,'title_words');qt=read(vc,'query_words')
    V=int((vc/'vocab_size').read_text())
    src=dataset(cache,vc,'train',fit,tt,qt,V);dst=dataset(cache,vc,part,ix,tt,qt,V)
    nei,sim=neighbors(src,dst)
    print('neighbors',len(src['query']),len(dst['query']),'top similarity',np.quantile(sim[:,0],[0,.1,.5,.9,1]),'seconds',time.monotonic()-clock,flush=True)
    libfile=HERE/'transfer.so'
    subprocess.run(['g++','-O3','-march=native','-fPIC','-shared','-std=c++17',str(HERE/'transfer.cpp'),'-o',str(libfile)],check=True)
    lib=ctypes.CDLL(str(libfile))
    i32=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS');f32=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
    u64=np.ctypeslib.ndpointer(np.uint64,flags='C_CONTIGUOUS')
    lib.transfer.argtypes=[ctypes.c_int]*2+[i32]*3+[f32]+[i32]*2+[u64]*2+[i32]*2+[f32]*6
    lib.transfer.restype=None
    tb=bitsets(tt);qb=bitsets(qt)
    output=np.empty((len(ix),2),dtype='float32');eff=np.empty((len(nei),3),dtype='float32')
    lib.transfer(len(nei),K,src['starts'],dst['starts'],nei,sim,src['title'],dst['title'],tb,qb,
        src['query'],dst['query'],src['x'],dst['x'],gain,expected,output,eff)
    assert np.isfinite(output).all()
    np.save(HERE/('transfer_'+mode+'.npy'),output)
    # Corrections are in log-odds units, while the incumbent has unit within-query spread.
    delta=2*output[:,0]
    group_dst=dst['g']
    base=read(ROOT/'v3','final_'+mode)
    baseline=standardize_by_query(group_dst,base)
    np.save(HERE/('pred_'+mode+'.npy'),flt(baseline+delta))
    # Standalone prior-corrected neighborhood votes (no incumbent needed).
    np.save(HERE/('standalone_'+mode+'.npy'),flt(output[:,1]))
    if mode=='valid':
        mask=days[ix]==3
        for fold in range(5):
            fbase=read(ROOT/'v3'/'selection'/'shortlist','inc_fold'+str(fold))
            z=standardize_by_query(group_dst[mask],fbase)
            np.save(HERE/('pred_fold'+str(fold)+'.npy'),flt(z+delta[mask]))
    group_cov=np.mean(eff[:,0]>0);quantiles=np.quantile(eff,[.1,.5,.9],axis=0).tolist()
    report=dict(k=K,fit_queries=len(src['query']),pred_queries=len(nei),coverage=float(group_cov),effective_quantiles=quantiles,
                delta_sd=float(np.std(delta)),runtime_s=time.monotonic()-clock)
    print(report,flush=True);(HERE/('stats_'+mode+'.json')).write_text(json.dumps(report))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['valid','early','test'])
    args=parser.parse_args();run(args.mode)
