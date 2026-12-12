"""Non-overlapping nests derived without target labels. No information outside a display."""
from v203.data import Blocks,ROOT,np
from v203.check import digest,write
from pathlib import Path
import pandas as pd,os,json
BASE=Path(os.environ.get('AVITO_NEST_CACHE','/dev/shm/avito207'))
OUT=ROOT/'results_v207/groups'
MODES=['topic','budget','history']
def segment(d,ix,a,mode):
    if mode=='topic':
        # The first new token, or zero when no such token exists.
        # A separate generic nest for titles that merely echo the query.
        q=d.query[d.group[ix],:,0];t=d.title[ix,:10,0]
        additional=(t>0)&(~(t[:,:,None]==q[:,None,:]).any(2))
        return np.where(additional.any(1),t[np.arange(len(t)),additional.argmax(1)],0)
    if mode=='budget':
        p=np.maximum(1.,a[:,1])
        mid=np.maximum(1.,a[:,26])
        return np.where(a[:,1]<=0,-100,np.rint(np.log2(p/mid)*1.5).clip(-9.,9.))
    # A history signature is shared by items from one latent category when available.
    return pd.factorize(pd.MultiIndex.from_arrays([a[:,9],a[:,12],a[:,13]]),sort=False)[0]
def grouping(d,ix,a,mode):
    if mode=='row':return np.arange(len(ix),dtype='int32'),len(ix)
    g=d.group[ix];h=segment(d,ix,a,mode)
    keys=pd.MultiIndex.from_arrays([g,h])
    code,names=pd.factorize(keys,sort=False)
    assert np.all(np.diff(names.get_level_values(0))>=0)
    return code.astype('int32'),len(names)
def reduce(code,num,p,a):
    rows=np.argsort(code,kind='stable')
    starts=np.r_[0,np.flatnonzero(np.diff(code[rows]))+1]
    n=np.diff(np.r_[starts,len(rows)])
    x=p[rows].astype('float32')
    avg=np.add.reduceat(x,starts,axis=0)/n[:,None]
    v=x[:,[0,1,2,7,9,10,12,13,14,17,18,23,24,28,34,41,47,56,57,58,66,74,75,76,80,87,88,92]]
    low=np.minimum.reduceat(v,starts,axis=0)
    high=np.maximum.reduceat(v,starts,axis=0)
    ctr=np.nan_to_num(np.clip(a[rows,0],.0001,.99).astype(float),nan=.01)
    share=ctr/np.maximum(a[rows,19],.001)
    mass=np.add.reduceat(ctr,starts)
    best=np.maximum.reduceat(ctr,starts)
    conc=np.add.reduceat(ctr**2,starts)/np.square(mass)
    top=(ctr==best[code[rows]]).astype(float)
    stat=np.column_stack([np.log1p(n),n/a[rows[starts],15],mass,best,conc,
                 best/mass,np.add.reduceat(share,starts),np.add.reduceat(top,starts),a[rows[starts],3]])
    features=np.concatenate([stat,avg,low,high],axis=1).astype('float32')
    assert features.shape[0]==num and np.isfinite(features).all()
    return features
def block(d,day,mode,train):
    a=np.load(ROOT/'cache/X_train.npy',mmap_mode='r')
    good=(d.day==day)
    if train:good&=d.positive
    idx=np.flatnonzero(np.repeat(good,d.sizes))
    a=a[idx]
    c,n=grouping(d,idx,a,mode)
    group=np.empty(n,dtype='int32')
    group[c]=d.group[idx]
    starts=np.r_[0,np.flatnonzero(np.diff(group))+1]
    sizes=np.diff(np.r_[starts,n])
    np.testing.assert_array_equal(group[starts],np.flatnonzero(good))
    p=d.x[idx].astype('float32')/32
    if mode=='row':
        feat=p
        prior=np.nan_to_num(np.clip(a[:,0].astype(float),.0001,.99),nan=.01)
    else:
        feat=reduce(c,n,p,a)
        prior=feat[:,2].astype(float)
    obs=dict(data=feat,offset=np.log(prior),size=sizes,code=c)
    if train:
        y=d.y[idx]
        ysum=np.bincount(c,weights=y,minlength=n)
        idcg=np.zeros(len(d.sizes))
        for t,weight in [(1,1.),(3,2.)]:
            count=np.bincount(d.group[idx][y>=t],minlength=len(idcg))
            idcg+=weight*np.r_[0,np.cumsum(1./np.log2(2+np.arange(10)))][np.minimum(count,10)]
        obs['label']=ysum/idcg[group]
        assert np.isfinite(obs['label']).all()
    return obs
