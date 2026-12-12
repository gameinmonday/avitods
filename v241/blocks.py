"""Protect a contact forecast only inside a rearrangement proposed by V240."""
from types import SimpleNamespace
import numpy as np
from v240.rules import order,changes

def proposals(b,s,delta):
    # A cut separates two independent rearrangements iff everything to its left
    # stays left. A running maximum of destination ranks locates all such cuts.
    rank=np.arange(len(s))-np.repeat(b.starts,b.sizes)
    old=np.lexsort((b.d.item,-s,b.d.group))
    p=order(b,s,dict(demand=delta))['demand']
    after=-p[old].astype(int)
    dst=np.repeat(b.starts,b.sizes)+after
    cut=np.maximum.accumulate(dst)==np.arange(len(s))
    assert cut[b.starts+b.sizes-1].all()
    ids=np.cumsum(np.r_[False,cut[:-1]])
    ix=np.flatnonzero(rank!=after)
    block,begin,labels=np.unique(ids[ix],return_index=True,return_inverse=True)
    before=rank[ix]
    last=after[ix]
    assert ((before>=1)&(before<10)&(last>=1)&(last<10)).all()
    weights=1./np.log2(2.+last)-1./np.log2(2.+before)
    np.testing.assert_allclose(np.add.reduceat(weights,begin),0.,atol=2.e-15)
    gidx=np.searchsorted(b.starts,ix,side='right')-1
    assert (gidx==gidx[begin][labels]).all()
    original=np.empty(len(s),float)
    original[old]=-rank
    return SimpleNamespace(old=original,proposal=p,begin=begin,labels=labels,ix=old[ix],
                  weights=weights,groups=gidx[begin],n=len(block),before=before,last=last)

def risk(plan,hp):
    # Compute expected lost/gained contact mass using only pairwise movements
    # within each minimal block. No known label enters these estimates.
    out={}
    p=hp[:,plan.ix].astype(float)
    expected=p[:,:,2]
    conditional=expected/np.maximum(p[:,:,1]+p[:,:,2],1.e-12)
    for name,q in [('direct',expected),('conditional',conditional)]:
        def aggregate(z):
            return np.add.reduceat(q*z[None,:],plan.begin,axis=1)
        lost=aggregate(np.maximum(-plan.weights,0))
        gained=aggregate(np.maximum(plan.weights,0))
        ratio=lost/np.maximum(gained,1.e-16)
        out[name]=ratio
    return out

def apply(plan,reject):
    assert reject.shape==(plan.n,)
    out=plan.proposal.copy()
    rows=plan.ix[reject[plan.labels]]
    out[rows]=plan.old[rows]
    return out
