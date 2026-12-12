"""Label-free geographic coverage and repeated search texts on D0–2."""
import numpy as np
from v240.build import ROOT,raw

def counts(group):
    s=np.r_[0,np.flatnonzero(group[1:]!=group[:-1])+1]
    return np.diff(np.r_[s,len(group)])

def report(through):
    ix=np.flatnonzero(raw('day')<through)
    cat,loc=raw('X')[ix,3:5].astype(np.int32).T
    query,title=[np.load(ROOT/f'nn_cache/train_{key}.npy',mmap_mode='r')[ix] for key in ['query','title']]
    group=raw('g')[ix]
    loc=np.unique(loc,return_inverse=True)[1]
    factor=loc.max()+1
    print('through',through,'rows',len(ix),'locations',factor,'categories',len(np.unique(cat)))
    print('top locations',np.sort(np.bincount(loc))[-15:][::-1].tolist())
    for name,key in [('category',cat),('search',group),('query',query),('title',title)]:
        key=key.astype(np.int64)
        joint=key*factor+loc
        cell,n=np.unique(joint,return_counts=True)
        sizes=counts(cell//factor)
        weights=np.add.reduceat(n,np.cumsum(sizes)-sizes)
        assert weights.sum()==len(key)
        quant=np.array([.1,.25,.5,.75,.9,.99])
        print(name,len(cell),'cells',len(sizes),'keys','multi rows',round(weights[sizes>1].sum()/len(key),4),
              'sizes',np.quantile(sizes,quant).round(2).tolist(),
              'row support',np.quantile(np.repeat(n,n),quant).round(2).tolist(),flush=True)
    for k in [query,title]:
        pair=k.astype(np.int64)*factor+loc
        product=np.unique(pair)
        occurrences=counts(product//factor)
        print('distinct keys with >=3 localities',int((occurrences>=3).sum()))
if __name__=='__main__':
    report(1)
    report(3)
