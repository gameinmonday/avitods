"""Independent enumerator covering fixed counts and mixtures of counts."""
from itertools import product
from v238.assign import assign,np
from scipy.special import logsumexp

def exact(a,b,o,c):
    states=np.array([v for v in product([0,1,3],repeat=len(a)) if v.count(1)==o and v.count(3)==c])
    v=(states==1)@a+(states==3)@b
    z=logsumexp(v)
    p=np.exp(v-z)
    return p@(states==1),p@(states==3),z

def run():
    rng=np.random.default_rng(238)
    tests=0
    sizes=np.arange(1,8)
    end=np.cumsum(sizes)
    a,b=rng.normal(size=(2,end[-1]))
    mix=np.zeros((len(end),8,8))
    o=np.zeros(len(a));c=np.zeros(len(a))
    for k,n in enumerate(sizes):
        s=slice(end[k]-n,end[k])
        for i in range(n+1):
            for j in range(n-i+1):
                wanted=exact(a[s],b[s],i,j)
                actual=assign([n],a[s],b[s],counts=[[i,j]])
                for x,y in zip(actual,wanted):np.testing.assert_allclose(x,y,atol=2.e-14,rtol=0.)
                m=rng.uniform()
                mix[k,i,j]=m
                o[s]+=m*wanted[0];c[s]+=m*wanted[1]
                tests+=1
    mo,mc,_=assign(end,a,b,weights=mix)
    np.testing.assert_allclose(mo,o,atol=2.e-14,rtol=0.)
    np.testing.assert_allclose(mc,c,atol=2.e-14,rtol=0.)
    print('Exact enumeration passed for',tests,'count pairs in seven slates, and their random mixtures.')
if __name__=='__main__':run()
