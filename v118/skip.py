"""The selected V118 intermittent-only rule. No query text, previous scores or labels required."""
from v118.trajectory import np,previous,links,keys

def adjustment(b,a,prior=None,item=None):
    """Pass optional V20 history arrays and same-item keys, both in the current row order."""
    prev,ok,dt=previous(b,a) if prior is None else prior
    row,parent,delay,count=links(b,a,prev,ok,dt)
    grand=np.where(parent>=0,parent[parent],-1)
    assert not (grand==np.arange(len(grand))).any()
    if item is None:
        item=keys('test' if b.d.name=='test' else 'train')[b.d.rows]
    assert np.shape(item)==(len(a),)
    # k: rows of C with a prior exposure in A, via the two display-level links A -> B -> C.
    k=np.flatnonzero(ok&(a[:,8]==0)&(grand[row]>=0)&(row[prev]==grand[row]))
    q=row[k]
    mid=parent[q]
    selected=np.abs(dt[k]-delay[q]-delay[mid])<=30
    # Exclude item occurrences anywhere inside the full intermediate display B.
    for length in np.unique(b.sizes[mid]):
        group=np.flatnonzero(b.sizes[mid]==length)
        ix=b.starts[mid[group],None]+np.arange(length)
        selected[group]&=~np.any(item[k[group],None]==item[ix],axis=1)
    active=k[selected]
    last=row[active]
    result=np.zeros(len(a),dtype=np.float64)
    overlap=np.interp(count[last]/b.sizes[last],[.2,.5],[1.,0.])
    rank=np.interp(a[active,16],[.5,.85],[.30,1.])
    result[active]=-.32*overlap*rank
    return result
