"""Audit protected positions and independently recompute price adjustments on V201 test slates."""
from types import SimpleNamespace as NS
from v206.interior import ROOT,verify_sources,edit,changes,np,pd,write,digest,OUT
from evaluate import group_starts
import json

def direct(b,a,take):
    """Literal row-by-row leave-one-out definition, vectorized in blocks of equal slate size."""
    x=a[:,:14].astype(float)
    p,v,n,h,m=[x[:,k] for k in [1,8,9,12,13]]
    valid=(p>0)&(m>0)&(h>=0)&(n>=2)&np.isfinite(p+m+h+n)
    odds=np.where(np.isfinite(a[:,0]),np.clip(a[:,0],.001,1.),.01).astype(float)
    q=np.repeat(np.arange(len(b.starts)),b.sizes)
    out=np.zeros(len(a))
    take=take[valid[take]&(v[take]==0)]
    for size in np.unique(b.sizes[q[take]]):
        rows=take[b.sizes[q[take]]==size]
        for lo in range(0,len(rows),4096):
            i=rows[lo:lo+4096,None]
            j=b.starts[q[i]]+np.arange(size)
            shared=valid[j]&(m[i]==m[j])&(n[i]==n[j])&(h[i]==h[j])&(j!=i)
            sign=np.sign(m[i]-p[j])
            observed=shared*v[j]
            unobserved=shared&(v[j]==0)
            use=(observed.sum(1)<n[i[:,0]])&(unobserved.sum(1)>=3)
            for k in (1,-1):use&=2*(observed*(sign==k)).sum(1)<=n[i[:,0]]
            r=i[use,0]
            uniform=unobserved[use].astype(float)
            hot=uniform*odds[j[use]]
            def mean(weight):return (weight*sign[use]).sum(1)/weight.sum(1)
            B=mean(uniform);W=mean(hot)
            xlog=np.tanh(np.log(p[r]/m[r])/.25)
            out[r]=np.clip(.1*xlog*B+np.clip(.6*xlog*(B-W),-.2,.2),-.25,.25)
    return out

def main():
    verify_sources()
    folder=ROOT/'results_v201/decision/follow'
    assert digest(folder/'scores.npy')==json.loads((folder/'export.json').read_text())['score_vector_sha256']
    prior=np.load(folder/'scores.npy')
    def arr(name):return np.load(ROOT/f'cache/{name}_test.npy',mmap_mode='r')
    a,g,item,day=map(arr,['X','g','item','day'])
    starts=group_starts(g)
    sizes=np.diff(np.r_[starts,len(a)])
    b=NS(starts=starts,sizes=sizes,d=NS(group=g,item=item))
    rank=np.arange(len(a))-np.repeat(starts,sizes)
    def order(v):return np.lexsort((item,-v,g))
    left=order(prior)
    inside=(rank>=3)&(rank<10)
    take=left[inside]
    d=changes(b,a)
    expected=direct(b,a,take)
    np.testing.assert_allclose(d['combined'][take],expected[take],rtol=0.,atol=2.e-12)
    result=edit(b,prior,d)['middle']
    right=order(result)
    np.testing.assert_array_equal(left[~inside],right[~inside])
    np.testing.assert_array_equal(np.sort(left[inside]),np.sort(right[inside]))
    active=np.logical_or.reduceat(left!=right,starts)
    touched=np.logical_or.reduceat(expected!=0,starts)
    assert not np.any(active&~touched)
    def counts(t):
        return dict(total=int(t.sum()),candidate=int((t&touched).sum()),order=int((t&active).sum()),
                    changed_ranks=int(np.count_nonzero(np.repeat(t,sizes)&(left!=right))))
    meta={str(k):counts(day[starts]==k) for k in np.unique(day)}
    meta['all']=counts(np.ones(len(starts),bool))
    write(OUT/'test_coverage.json',meta)
    print(meta,flush=True)
    verify_sources()

if __name__=='__main__':main()
