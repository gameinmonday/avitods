"""Price-side counts constrained by known views, and circular timing for return visits."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v196/history'

def side(b,a):
    price,v,n,elapsed,m=(a[:,k].astype(float) for k in (1,8,9,12,13))
    usable=(price>0)&(m>0)&(n>=2)&(elapsed>=0)&np.isfinite(price+m+n+elapsed)
    i=np.flatnonzero(usable)
    row=np.repeat(np.arange(len(b.starts)),b.sizes)
    g,groups=pd.factorize(pd.MultiIndex.from_arrays([row[i],n[i],elapsed[i],m[i]]),sort=False)
    p=price[i]
    lower=p<m[i]
    higher=p>m[i]
    def group_sum(x):return np.bincount(g,weights=x,minlength=len(groups))[g]
    low=group_sum(lower*v[i])
    high=group_sum(higher*v[i])
    seen=group_sum(v[i])
    hidden=n[i]-seen
    possible=(hidden>=1)&(2*np.maximum(low,high)<=n[i])
    # Positive imbalance: more low-priced views already seen. The hidden half may lean higher.
    balance=(low-high)/np.maximum(hidden,1.)
    # Approximate scarcity by currently unviewed competing offers. Positive when few are expensive.
    count=group_sum(v[i]==0)
    signs=(lower.astype(float)-higher)*(v[i]==0)
    bias=(group_sum(signs)-signs)/np.maximum(count-1,1.)
    prob=np.where(np.isfinite(a[i,0]),np.clip(a[i,0],.001,1),.01)
    weighted=(group_sum(signs*prob)-signs*prob)/np.maximum(group_sum((v[i]==0)*prob)-(v[i]==0)*prob,.001)
    ok=possible&(v[i]==0)&(count>=4)
    return dict(pos=i[ok],n=n[i][ok],seen=seen[ok],hidden=hidden[ok],low=low[ok],high=high[ok],
                bias=bias[ok],weighted=weighted[ok],balance=balance[ok],log=np.log(p[ok]/m[i][ok]),
                elapsed=elapsed[i][ok])

def circ(a):
    t=a[:,10].astype(float)
    obs=(a[:,8]>0)&(t>=0)&np.isfinite(t)
    h=np.where(obs,t,0.)
    phase=np.abs(np.remainder(h+12.,24.)-12.)
    return dict(obs=obs,h=h,phase=phase)
