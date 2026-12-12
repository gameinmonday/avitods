"""Public V258 review. Standalone list computation without research score caches."""
import numpy as np


def review(b,prior,demand,penalty,prob):
    """Continuous V225, V240 offsets, V235 penalty, three V6 forecasts -> V258 scores."""
    n=len(prior)
    assert demand.shape==penalty.shape==b.d.item.shape==(n,)
    assert np.isin(demand,[0.,.10,-.10]).all()
    assert np.isin(penalty,[0.,-.10]).all()
    assert prob.shape==(3,n,3) and np.isfinite(prior).all()
    np.testing.assert_allclose(prob.sum(axis=2),1.,atol=2.e-6,rtol=0.)
    old=np.lexsort((b.d.item,-prior,b.d.group))
    destination=old.copy()
    values=prior[old].copy()
    # Deduplicate tied continuous scores in the same lexical order used by V240.
    same=b.d.group[old[1:]]==b.d.group[old[:-1]]
    while True:
        ties=np.flatnonzero(same&(values[1:]>=values[:-1]))
        if not len(ties):
            break
        values[ties+1]=np.nextafter(values[ties],-np.inf)
    weight=1./np.log2(2.+np.arange(10))
    positive=prior+demand
    for start,length in zip(b.starts,b.sizes):
        if length<3:
            continue
        selected=slice(start+1,start+min(length,10))
        rows=old[selected]
        if not demand[rows].any():
            continue
        full=sorted(rows,key=lambda i:(-positive[i],b.d.item[i]))
        outside=set(rows[2:])
        if not any(i in outside and demand[i]>0. for i in full[:2]):
            destination[selected]=full
            continue
        def reduced(i):
            value=prior[i] if i in outside and demand[i]>0. else positive[i]
            return -value,b.d.item[i]
        prefix=sorted(rows,key=reduced)[:2]
        cap=prefix+[i for i in full if i not in prefix]
        difference=prob[:,full,2].astype(float)-prob[:,cap,2].astype(float)
        votes=(difference@weight[1:1+len(rows)]>=-1.e-15).sum()
        destination[selected]=full if votes>=2 else cap
    final=np.empty_like(values)
    final[destination]=values
    return final+penalty


def test(b,a,prior,demand,prob):
    """Supply demand from v240.predict.prepare(b, prior)[1].discount."""
    from v235.predict import test as prices
    return review(b,prior,demand,prices(b,a)["penalty"],prob)
