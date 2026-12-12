"""Learn fair log prices from title words on past items. Does not read labels or fit token statistics on validation data."""
from pathlib import Path
from zlib import crc32
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import cg,LinearOperator
from nn import words
from v9.history_shift import keys,ROOT
OUT=ROOT/'results_v163/price'
WIDTH=2**18
def matrix(part):
    idx=[];sizes=[]
    for f in pd.read_csv(ROOT/f'data/{part}.csv.gz',usecols=['title'],keep_default_na=False,chunksize=200000):
        code,titles=pd.factorize(f.title,sort=False)
        rows=[sorted(set(crc32(w.encode())%WIDTH for w in words(s)[:15])) for s in titles]
        for i in code:
            idx.extend(rows[i]);sizes.append(len(rows[i]))
    return csr_matrix((np.ones(len(idx)),np.array(idx,dtype='i'),np.r_[0,np.cumsum(sizes)]),shape=(len(sizes),WIDTH))
def load(part,s):return np.load(ROOT/f'cache/{s}_{part}.npy',mmap_mode='r')
def logprice(X):
    p=X[:,1].astype(float)
    return np.log(np.where(np.isfinite(p)&(p>=5),p,np.nan))
def fit(x,y,cat,ix):
    x=x[ix]
    target=pd.Series(y[ix])
    med=target.groupby(cat[ix]).median()
    b=np.clip(target.to_numpy()-med.loc[cat[ix]].to_numpy(),-3.,3.)
    n=x.shape[1]
    ridge=12.
    diag=x.sum(0).A1+ridge
    coef,status=cg(LinearOperator((n,n),matvec=lambda t:x.T@(x@t)+ridge*t,dtype=float),x.T@b,
                   M=LinearOperator((n,n),matvec=lambda t:t/diag,dtype=float),rtol=2e-4,maxiter=40)
    return med,float(target.median()),coef,diag-ridge,status
def predict(model,xt,ct):
    med,mu,coef,count,status=model
    baseline=med.reindex(ct).fillna(mu).values
    known=(xt@(count>=12).astype(float))/np.maximum(1.,xt.sum(1).A1)
    return np.column_stack([baseline+xt@coef,baseline,known])
def make(test=False):
    OUT.mkdir(exist_ok=True,parents=True)
    day=load('train','day');a=load('train','X')
    label=logprice(a);cat=a[:,3].astype('i')
    item=keys('train')
    x=matrix('train')
    assert len(label)==len(item)==x.shape[0]
    scores=np.full((len(label),3),np.nan,'f')
    for end in ([5] if test else [1,2,3]):
        ids=np.flatnonzero((day<end)&np.isfinite(label))
        # Keep one row per item, latest day, first observation within day.
        ids=ids[np.argsort(-day[ids].astype(int),kind='stable')]
        ids=ids[np.unique(item[ids],return_index=True)[1]]
        model=fit(x,label,cat,ids)
        if test:
            p=predict(model,matrix('test'),load('test','X')[:,3].astype('i'))
            np.save(OUT/'test.npy',p.astype('f'))
        else:
            val=np.flatnonzero((day>=3) if end==3 else (day==end))
            scores[val]=predict(model,x[val],cat[val])
            print(end,len(ids),model[-1],np.nanmedian(abs(scores[val,:2]-label[val,None]),axis=0),flush=True)
            if end==1:
                extra=np.flatnonzero(day==4)
                np.save(OUT/'gap.npy',predict(model,x[extra],cat[extra]).astype('f'))
    if not test:np.save(OUT/'train.npy',scores)
if __name__=='__main__':make()
