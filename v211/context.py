"""Reconstruct the incumbent V209 scale and the original V207 category-history adjustment."""
from types import SimpleNamespace as NS
from v209.combine import anchor,ordered,execute,OUT as V209,verify,ROOT,np,pd,rerank
from v207.boost import get
from v186.context import dataset,PreparedNDCG,ci,original
V207=ROOT/'results_v207/nested'
def baseline(b,a,z):
    s=anchor(b,a,z)
    ranking=execute(b,a,s)['joint']
    value=ordered(b,s,ranking)
    verify(b,value,V209,'joint')
    return s,value
def profiles(b,a):
    # Equivalent to factoring (9,12,13), then factoring (display,profile) in V207.
    codes=pd.factorize(pd.MultiIndex.from_arrays([b.d.group,a[:,9],a[:,12],a[:,13]]),sort=False)[0]
    assert codes.min()==0
    return codes
def history(b,a,h,gap=False):
    day=int(b.d.name)
    if day==0:return np.zeros(len(a))
    assert h==min(day,3) or (gap and h==1 and day==4)
    code,row=get('row',h,day)
    np.testing.assert_array_equal(code,np.arange(len(a)))
    ids,nest=get('history',h,day)
    np.testing.assert_array_equal(ids,profiles(b,a))
    sums=np.stack([np.log(np.bincount(ids,weights=np.exp(x))) for x in row.T],axis=1)
    diff=(nest-sums)[ids]
    center=np.repeat(np.add.reduceat(diff,b.starts,axis=0)/b.sizes[:,None],b.sizes,axis=0)
    return np.clip(.10*(diff-center).mean(1),-.10,.10)
def mixed(b,a):
    mask=np.zeros(len(b.starts),bool)
    for j in [9,12,13]:
        x=np.nan_to_num(a[:,j],nan=-1e9)
        mask|=np.maximum.reduceat(x,b.starts)!=np.minimum.reduceat(x,b.starts)
    return mask
def active(b,a):
    m=mixed(b,a)
    ix=np.flatnonzero(np.repeat(m,b.sizes))
    count=b.sizes[m]
    small=NS(starts=count.cumsum()-count,sizes=count,d=NS(group=b.d.group[ix],item=b.d.item[ix],rows=b.d.rows[ix],name=b.d.name))
    return m,ix,small
def summaries(b,a):
    # For displays with multiple history signatures only. Counts of category views
    # are duplicated across sibling items and must be read exactly once per class.
    code=profiles(b,a)
    n=np.bincount(code)
    row=np.empty(len(n),int)
    row[code]=np.arange(len(code))
    q=np.repeat(np.arange(len(b.starts)),b.sizes)[row]
    assert np.all(q[1:]>=q[:-1])
    starts=np.r_[0,np.flatnonzero(q[1:]!=q[:-1])+1]
    assert np.array_equal(q[starts],np.arange(len(b.starts)))
    assert np.all(np.bincount(q)>=2)
    x=a.astype(float,copy=False)
    def total(v):return np.bincount(code,weights=v)
    def best(v):
        arr=np.full(len(n),-np.inf)
        np.maximum.at(arr,code,v)
        return arr
    def load(j,empty=0.):return np.nan_to_num(x[:,j],nan=empty)
    p=load(0,.01).clip(.0001,.99)
    v=load(9)[row]
    seen=total(load(8))
    age=load(12,7.*24)[row]
    c=total(p)
    return NS(code=code,q=q,starts=starts,n=n,ctr=c,best=best(p),concentration=total(p*p)/c**2,
              views=v,age=age,seen=seen,share=load(11)[row],budget=load(13)[row],
              last=-best(np.where(load(8)>0,-load(10,np.inf),-np.inf)),exposure=n/b.sizes[q],
              his=np.maximum(v-seen,0.))
