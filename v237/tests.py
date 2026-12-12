"""Regression tests. Posterior estimates must not depend on batch composition or order."""
from v237.checks import (OUT, NAMES, history, fit, forecasts, forecasts_for_pairs, variants, pair_swaps)
from v233.masked import dataset,compact,read,PreparedNDCG,CACHE
import numpy as np
from v237.model import report,post
import json

def run():
    data=[history(k) for k in range(3)]
    mdl=fit(data)
    expected=json.loads((OUT/'model_3.json').read_text())
    assert report(mdl)==expected
    rng=np.random.default_rng(237)
    for record in data:
        xx=record['x'].copy()
        xx[::50,:]+=123456
        z=record['logit']
        model=mdl['posterior']
        ref=post.moments(xx,z,model)
        for ix in [rng.permutation(len(xx)), np.arange(0,len(xx),4),np.array([0]),np.array([1])]:
            result=post.moments(xx[ix],z[ix],model)
            for x,y in zip(result,ref):
                np.testing.assert_allclose(x,y[ix],atol=2.e-15,rtol=0.)
    print('Posterior invariant to permutations, subsetting and singleton batches.')
    b,a,z=dataset(3)
    s=read('3')
    h=forecasts(b)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    small,ix=compact(b,ok)
    x=a[ix].copy()
    mat=np.load(CACHE/'d3_views.npy',mmap_mode='r')
    hp=h[:,ix,:]
    np.testing.assert_array_equal(s[ix],mat[0])
    t=forecasts_for_pairs(b,a,s,h,mdl)
    u=forecasts_for_pairs(small,x,mat[0],hp,mdl)
    tmp=np.repeat(ok,b.sizes)[t['i']]
    for key in ['i','j']:np.testing.assert_array_equal(t[key][tmp],ix[u[key]])
    for key in list(t)[2:]:
        np.testing.assert_allclose(t[key][tmp],u[key],atol=2.e-15,rtol=0.)
    for k,j in variants(t).items():
        l=variants(u)[k]
        v=pair_swaps(b,s,t,j,1,9)[0][ix]
        w=pair_swaps(small,mat[0],u,l,1,9)[0]
        np.testing.assert_array_equal(v,w)
    print('D3 compact slates and full dataset are identical across all head variants.')
if __name__=='__main__':run()
