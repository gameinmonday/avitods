"""Portable V238 posterior inference on complete slates. No labels or submissions."""
from pathlib import Path
from types import SimpleNamespace as NS
import json
from v238.material import ROOT,np,NAMES,forecasts,inputs,context
from v238.model import components

MODEL=ROOT/'results_v238/test/model.json'

def load_model(path=MODEL):
    raw=json.loads(Path(path).read_text())
    if raw['features']!=NAMES:raise ValueError('V238 feature mismatch')
    model={k:np.asarray(raw[k],dtype=np.float64) for k in ['coef','posterior','table']}
    assert model['coef'].shape==(2,len(NAMES))
    assert model['posterior'].shape==(len(NAMES),len(NAMES))
    assert model['table'].shape==(20,11,4)
    for v in model.values():assert np.isfinite(v).all()
    np.testing.assert_allclose(model['table'].sum(axis=(1,2)),1.,atol=2.e-15,rtol=0.)
    return model

def reorder(b,s,x,t,model):
    """Independent matching of disjoint adjacent swaps in the top ten."""
    order=np.lexsort((b.d.item,-s,b.d.group))
    position=np.arange(len(s))-np.repeat(b.starts,b.sizes)
    k=np.flatnonzero((position>0)&(position<10))
    i=order[k-1];j=order[k]
    q=t['effect'][j]-t['effect'][i]
    e=t['engagement'][j]-t['engagement'][i]
    profit=q+.25*e-(s[i]-s[j])
    ids=np.flatnonzero((q>0)&(e>0)&(profit>0))
    d=x[j[ids]].astype(np.float64)-x[i[ids]]
    signal=d@model['coef'][1]
    uncertainty=np.sqrt(np.einsum('ij,ij->i',d@model['posterior'],d).clip(min=0.))
    ids=ids[signal>uncertainty]
    p=s.copy()
    if not len(ids):return p
    r=position[k[ids]]
    high=i[ids];low=j[ids]
    mass=(t['active'][high]+t['active'][low])*(1./np.log2(1+r)-1./np.log2(2+r))
    gain=profit[ids]*mass
    assert np.all(gain>0.)
    groups=b.d.group[high]
    bounds=np.r_[0,np.flatnonzero(np.diff(groups)!=0)+1,len(groups)]
    # Only eligible edges are traversed. A state stores the best path so far
    # and its edge list. Ties keep the earlier optimum.
    for start,stop in zip(bounds[:-1],bounds[1:]):
        old=best=(0.,())
        last=-2
        for edge in range(int(start),int(stop)):
            candidate=old if last==r[edge]-1 else best
            old=best;last=r[edge]
            score=candidate[0]+gain[edge]
            if score>best[0]:best=(score,candidate[1]+(edge,))
        for edge in best[1]:
            a,c=high[edge],low[edge]
            p[a],p[c]=s[c],s[a]
    return p

def predict(b,a,s,h,model):
    x=inputs(b,a,s,h)
    t=components(b,x,context(b,h),model)
    return reorder(b,s,x,t,model)

def blocks(b,limit=2048):
    for start in range(0,len(b.starts),limit):
        sl=slice(start,start+limit)
        r=b.starts[start];n=int(b.sizes[sl].sum())
        rows=slice(r,r+n)
        sub=NS(starts=b.starts[sl]-r,sizes=b.sizes[sl],d=NS(name=b.d.name,rows=b.d.rows[rows],
            group=b.d.group[rows],item=b.d.item[rows]))
        yield sub,rows

def test(b,a,s):
    """Input is the continuous V225 score, with complete test data in original order."""
    assert b.d.name=='test' and s.shape==(len(a),) and np.isfinite(s).all()
    np.testing.assert_array_equal(b.d.rows,np.arange(len(a)))
    for k,data in [('g',b.d.group),('item',b.d.item)]:
        np.testing.assert_array_equal(data,np.load(ROOT/f'cache/{k}_test.npy',mmap_mode='r'))
    h=forecasts(b);m=load_model()
    result=np.empty_like(s)
    for sub,rows in blocks(b):
        result[rows]=predict(sub,a[rows],s[rows],h[:,rows],m)
    return result
