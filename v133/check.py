"""Check the sparse substitute masses against a direct set-based reference."""
from v133.nest import mass,compile_kernel,np,write,OUT
def verify():
    rng=np.random.default_rng(133073)
    sizes=np.array([1,2,5,14,25,35,50])
    group=np.repeat(np.arange(len(sizes)),sizes)
    starts=sizes.cumsum()-sizes
    n=len(group)
    title=rng.integers(0,18,size=n)
    tokens=np.zeros((n,12),np.int32)
    for x in tokens:
        k=int(rng.integers(0,13))
        x[:k]=rng.choice(np.arange(1,16),k,replace=False)
    price=rng.choice([0,1,50,60,70,80,90,99,100,115],size=n).astype(float)
    score=rng.normal(size=n)
    kernel=compile_kernel()
    actual=mass(kernel,starts,tokens,title,price,score)
    ref=np.zeros_like(actual)
    for i in range(n):
        for j in np.flatnonzero(group==group[i]):
            if i==j or min(price[i],price[j])<=0:continue
            delta=abs(np.log1p(price[i])-np.log1p(price[j]))
            if delta>.55:continue
            u=set(tokens[i])-{0};v=set(tokens[j])-{0}
            exact=title[i]==title[j]
            if not exact and (len(u&v)<2 or len(u&v)*2<len(u|v)):continue
            s=(1 if exact else len(u&v)/len(u|v))**2*np.exp(-delta/.24)
            p=np.exp(.65*score[j])/(np.exp(.65*score[i])+np.exp(.65*score[j]))
            ref[i]+=np.array([s*p,s*p*exact,.5*s])
    np.testing.assert_allclose(actual,ref,atol=1e-13,rtol=0)
    perm=np.concatenate([rng.permutation(np.flatnonzero(group==i)) for i in range(len(sizes))])
    test=mass(kernel,starts,tokens[perm],title[perm],price[perm],score[perm])
    np.testing.assert_allclose(test,actual[perm],atol=1e-13,rtol=0)
    write(OUT/'check.json',dict(seed=133073,rows=n,sizes=sizes.tolist(),brute_max=float(abs(actual-ref).max()),
                            permuted_max=float(abs(actual[perm]-test).max())))
if __name__=='__main__':verify()
