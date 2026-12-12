"""Estimate a shift between inferred groups of logical categories after a changed query."""
from v118.trajectory import ROOT,np,previous,links
from v9.history_shift import keys
import pandas as pd
OUT=ROOT/'results_v143/shift'


def context(b,a,prior=None,item=None,queries=None):
    part='test' if b.d.name=='test' else 'train'
    if prior is None:prior=previous(b,a)
    if item is None:item=keys(part)[b.d.rows]
    if queries is None:
        queries=np.load(ROOT/f'nn_cache/{part}_query.npy',mmap_mode='r')[b.d.rows[b.starts]]
    row,parent,dt,support=links(b,a,*prior)
    # Filter to actual history. Mixed-category slates are marked separately.
    c=np.nan_to_num(a[:,9],nan=0.)
    m=np.nan_to_num(a[:,13],nan=-1.)
    t=np.nan_to_num(a[:,12],nan=-1.)
    mixed=np.logical_or.reduce([np.maximum.reduceat(x,b.starts)!=np.minimum.reduceat(x,b.starts)
                                 for x in (c,m,t)])
    slates=np.flatnonzero((parent>=0)&(a[b.starts,7]>0))
    now,earlier=slates,parent[slates]
    sizes=b.sizes[now];before=b.sizes[earlier]
    def expand(q):
        n=b.sizes[q]
        return np.arange(n.sum())+np.repeat(b.starts[q]-np.cumsum(n)+n,n)
    idx=expand(now);src=expand(earlier)
    assert np.all(row[idx]==np.repeat(now,sizes))
    assert np.all(row[src]==np.repeat(earlier,before))
    # Guard against a shared offer with inconsistent clocks. Reconstruct all shared IDs.
    g=np.repeat(now,sizes);h=np.repeat(now,before)
    old=pd.MultiIndex.from_arrays([h,item[src]])
    shared=old.get_indexer(pd.MultiIndex.from_arrays([g,item[idx]]))
    known=np.flatnonzero(shared>=0)
    target=idx[known];past=src[shared[known]]
    lag=(a[target,2].astype(float)-a[past,2])*86400.
    fail=(lag<=0)|(abs(lag-dt[g[known]])>20)
    trusted=np.ones(len(b.starts),bool)
    trusted[g[known[fail]]]=False
    # Logical categories have no released identifier. Same historical category
    # views and median price define a proxy; blanks are a single pool.
    profile=np.r_[idx,src]
    group=pd.factorize(pd.MultiIndex.from_arrays([np.r_[g,h],c[profile],m[profile]]),sort=False)[0] if len(profile) else np.empty(0,np.int64)
    cur,prev=group[:len(idx)],group[len(idx):]
    n=len(group)
    current_count=np.bincount(cur,minlength=n)[cur]
    old_count=np.bincount(prev,minlength=n)[cur]
    u=np.nan_to_num(a[:,11].astype(float),nan=0.)
    avg=np.add.reduceat(u,b.starts)/b.sizes
    ushare=u[idx]
    return dict(pos=idx,group=g,mixed=mixed[g],parent=parent[g],trusted=trusted[g],changed=(queries[g]!=queries[parent[g]]),
                share=ushare,contrast=ushare-avg[g],activity=avg[g]-avg[parent[g]],
                ratio=current_count/b.sizes[g],before=old_count/b.sizes[parent[g]],
                count=current_count,old_count=old_count,delay=dt[g],support=support[g],
                repeat=shared>=0,seen=a[idx,8]>0)
