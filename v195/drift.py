"""Estimate pCTR preference innovations using only common offers on a linked earlier slate."""
from v118.trajectory import ROOT,np,previous,links,keys
import pandas as pd
OUT=ROOT/'results_v195/drift'

def matched(b,a,pointers=None,item=None,query=None):
    """Match all common products, vetoing an entire link when one publication age contradicts it."""
    part='test' if b.d.name=='test' else 'train'
    if pointers is None:pointers=previous(b,a)
    if item is None:item=keys(part)[b.d.rows]
    if query is None:query=np.load(ROOT/f'nn_cache/{part}_query.npy',mmap_mode='r')[b.d.rows[b.starts]]
    g,parent,lag,support=links(b,a,*pointers)
    now=np.flatnonzero(parent>=0)
    def expand(q):
        n=b.sizes[q]
        return np.arange(n.sum())+np.repeat(b.starts[q]-np.cumsum(n)+n,n)
    current=expand(now);past=expand(parent[now])
    old=pd.MultiIndex.from_arrays([np.repeat(now,b.sizes[parent[now]]),item[past]])
    shared=old.get_indexer(pd.MultiIndex.from_arrays([g[current],item[current]]))
    ix=np.flatnonzero(shared>=0)
    i=current[ix];j=past[shared[ix]]
    dt=(a[i,2].astype(float)-a[j,2])*86400
    bad=(dt<=0)|(abs(dt-lag[g[i]])>20)
    trusted=np.ones(len(b.starts),bool)
    trusted[g[i[bad]]]=False
    valid=trusted[g[i]]
    for column in (1,4,7,8,9):
        valid&=a[i,column]==a[j,column]
    valid&=(a[i,0]>0)&(a[j,0]>0)
    i,j=i[valid],j[valid]
    hist=(a[i,9]>0)&(a[i,13]==a[j,13])&(a[i,7]>0)
    recent=(a[i,12].astype(float)-a[j,12])*3600.
    aligned=hist&(np.abs(recent-lag[g[i]])<=20)
    ng=len(b.starts)
    n=np.bincount(g[i],minlength=ng)
    common=np.bincount(g[i],weights=aligned,minlength=ng)
    mask=n[g[i]]>=4
    i,j=i[mask],j[mask]
    return dict(pos=i,past=j,group=g[i],old=parent[g[i]],delay=lag[g[i]],support=n[g[i]],aligned=common[g[i]]>=2,
                repeat=query[g[i]]==query[g[j]],fraction=n[g[i]]/b.sizes[g[i]],prior_fraction=n[g[i]]/b.sizes[g[j]])

def metrics(b,a,pointers=None,item=None,query=None):
    d=matched(b,a,pointers,item,query)
    i,j,g=d['pos'],d['past'],d['group']
    def logit(x):
        p=np.clip(x.astype(float),.001,.999)
        return np.log(p)-np.log1p(-p)
    x=logit(a[i,0]);old=logit(a[j,0])
    now=pd.DataFrame(dict(g=g,x=x,old=old,change=x-old))
    grp=now.groupby('g',sort=False)
    mu=grp.change.transform('median').to_numpy()
    rank=grp.x.rank(pct=True).to_numpy()
    then=grp.old.rank(pct=True).to_numpy()
    residual=x-old-mu
    scale=grp.change.transform('std').to_numpy()
    d.update(rank=rank,then=then,shift=rank-then,raw=x-old,mu=mu,residual=residual,
             scale=scale,standard=residual/np.maximum(.05,scale),old_pct=a[j,16].astype(float),
             new_pct=a[i,16].astype(float),seen=a[i,8]>0,entered=(a[i,16]>=.8)&(a[j,16]<.8))
    return d
