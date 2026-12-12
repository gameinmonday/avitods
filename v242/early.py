"""Resampled V240 corrections assessed only on early dates, with fixed shifts and ranks."""
import numpy as np
from v240.build import read as full,ROOT
from v240.rules import changes
from v240.screen import benchmark
from v242.views import compact,read
OUT=ROOT/'results_v242/early'

def signed(x,minimum=5):
    # Stored numerators are twice the counts below the candidate plus tied rows.
    n=x[...,0]
    above=2*x[...,2]>=3*n
    low=2*x[...,1]<=n
    high=2*x[...,1]>=3*n
    return (n>=minimum)*above*(low.astype(np.int8)-high.astype(np.int8))

def ensemble(a,f,halves):
    assert f.shape==(len(a),3) and halves.shape==(len(a),4,3)
    v=signed(halves)
    base=signed(f)
    active=(a[:,1]>0)&(a[:,8]==0)
    pos=(v>0).sum(axis=1)
    neg=(v<0).sum(axis=1)
    assert ((pos+neg)<=4).all()
    # Strong agreement permits adding a missing direction. Opposing votes prevent it.
    strict=((pos==4).astype(float)-(neg==4))
    broad=((pos>=3)&(neg==0)).astype(float)-((neg>=3)&(pos==0))
    vote=(pos+(base>0)>=3).astype(float)-(neg+(base<0)>=3)
    exact=(base==0)
    agreed=(v==base[:,None]).sum(1)
    conflicting=(v==-base[:,None]).sum(1)>0
    mean=v.mean(axis=1)
    # Each archived listing can appear at most twice across the four views.
    pooled=signed(halves.sum(axis=1,dtype=np.int32),minimum=10)
    effects=dict(demand=base,replace=vote,
        mean=(base+4*mean)/5,blend=(base+mean)/2,
        firm=base*(agreed>=2)*~conflicting,
        shrink=base*(1+agreed)/5,pooled=pooled,
        strict=base+exact*strict,expand=base+exact*broad)
    return {k:d.astype(float)*active for k,d in effects.items()}

def directions(key,a):
    x=full(key)
    halves=read(key)
    d=ensemble(a,compact(x),halves)
    np.testing.assert_array_equal(changes(a,x)['demand'],.10*d['demand'])
    return d

if __name__=='__main__':
    benchmark(OUT,lambda day,b,a,s:directions(str(day),a),where=('inner',))
