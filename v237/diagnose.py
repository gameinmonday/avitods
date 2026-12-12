"""Estimate action calibration and pairwise IDCG opportunities on D0–2 only."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import brentq
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v237'
def forecasts(b,gap=False):
    from v70.consensus import heads
    if gap:
        assert b.d.name=='4'
        path=Path('/tmp/gap98')
        np.testing.assert_array_equal(b.d.rows,np.load(path/'provenance/test_rows.npy'))
        p=np.stack([np.load(path/f'gap_networks/{k}.npy') for k in (20262,67031,67049)])
    else:p=heads(b)
    assert p.shape==(3,len(b.d.rows),3)
    np.testing.assert_allclose(p.sum(2),1.,atol=2.e-6,rtol=0.)
    return p
def graph(b,s):
    order=np.lexsort((b.d.item,-s,b.d.group))
    rank=np.empty_like(order)
    rank[order]=np.arange(len(order))-np.repeat(b.starts,b.sizes)
    return order,rank
def edges(b,s,maximum=10):
    order,rank=graph(b,s)
    k=np.flatnonzero((rank[order]>0)&(rank[order]<=maximum))
    return order[k-1],order[k],rank[order[k]]
def discount(n):
    w=np.r_[0,np.cumsum(1/np.log2(2+np.arange(10)))]
    return w[np.minimum(10,n)]
def pair_targets(b,s):
    y=b.d.y.astype(int)
    i,j,r=edges(b,s)
    pos_i=y[i]>0;pos_j=y[j]>0
    choose=pos_i^pos_j;both=pos_i&pos_j
    def rest(cond):return np.repeat(np.add.reduceat(cond,b.starts,dtype=int),b.sizes)[i]-cond[i]-cond[j]
    K=rest(y>0);C=rest(y==3)
    assert np.all((C>=0)&(C<=K))
    d1=1./(discount(K+1)+2*discount(C))
    d3=3./(discount(K+1)+2*discount(C+1))
    d31=2./(discount(K+2)+2*discount(C+1))
    assert np.all(d3>=d1-1.e-14)
    measured=(y[j]-y[i])/(discount(K+pos_i+pos_j)+2*discount(C+(y[i]==3)+(y[j]==3))).clip(min=1)
    exact=(pos_j.astype(int)-pos_i)*d1+choose*((y[j]==3).astype(int)-(y[i]==3))*(d3-d1)+both*((y[j]==3).astype(int)-(y[i]==3))*d31
    np.testing.assert_allclose(measured,exact,atol=1.e-15,rtol=0.)
    # Only training data. No predicted pair sees its own ideal DCG.
    return dict(i=i,j=j,rank=r,selected=choose,lower=pos_j,d1=d1*choose,e=(d3-d1)*choose,b=d31*both,both=both,extra=K,c=C)
def one(day):
    from v233.base import dataset,current
    assert day in (0,1,2)
    b,a,z=dataset(day)
    s=current(b,a,z)
    q=forecasts(b).mean(0,dtype=np.float64)
    r=q[:,2]/q[:,1:].sum(1)
    y=b.d.y
    print(day,'contacts',np.sum(y==3),'expected|action',r[y>0].sum(),'expected',q[:,2].sum(),
          'cond range',np.quantile(r[y>0],[.01,.1,.25,.5,.75,.9,.99]),'sum act',q[:,1:].sum(),'real act',(y>0).sum(),flush=True)
    data=pair_targets(b,s)
    rows=[]
    for slot in [1,2,3,4,5,6,7,8,9,10,0]:
        ok=data['rank']==slot if slot else np.ones(len(data['rank']),bool)
        i,j=(data[k][ok] for k in ['i','j'])
        step=s[i]-s[j]
        w=data['d1'][ok]
        loss=data['lower'][ok]
        try:beta=brentq(lambda v: (w*step)@(loss-expit(-v*step)),-3.,5.)
        except ValueError:beta=np.nan
        rows.append(dict(day=day,rank=slot,n=len(i),left=w@~loss,right=w@loss,both=int(data['both'][ok].sum()),
                    ratio=data['e'][ok].sum()/w.sum(),coupled=data['b'][ok].sum()/w.sum(),beta=beta,gap=np.median(step)))
    return rows
if __name__=='__main__':
    d=pd.DataFrame([x for k in range(3) for x in one(k)])
    d.to_csv(OUT/'diagnostic.csv',index=False)
    print(d.groupby('rank').mean().round(3).to_string())
