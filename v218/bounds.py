"""Sharp finite-slate bounds for arbitrary unseen 0/1/3 labels, using no test labels."""
from itertools import product,permutations
from v218.panel import OUT,REFS,np,pd,test_scores,D

def maximum(lost):
    # For any level set of positive labels, choose k indices with the largest
    # positive discount difference. Achieved with a binary action vector.
    values=np.sort(np.maximum(lost,0.),axis=1)[:,::-1]
    return np.max(np.cumsum(values,axis=1)/np.cumsum(D),axis=1)

def verify_formula():
    count=0
    for n in [2,3,4,5,11]:
        labels=np.array(list(product([0,1,3],repeat=n))[1:],dtype=float)
        disc=np.r_[D,np.zeros(max(0,n-10))][:n]
        denominator=np.sort(labels,axis=1)[:,::-1]@disc
        rng=np.random.default_rng(132+n)
        cases=list(permutations(range(n))) if n<=5 else [rng.permutation(n) for _ in range(10)]
        for order in cases:
            loss=disc-disc[list(order)]
            bound=maximum(np.r_[loss[:10],np.zeros(max(0,10-n))][None,:])[0]
            direct=np.max((labels@loss)/denominator)
            assert abs(bound-direct)<1.e-14
            count+=len(denominator)
    return count

def capacity(b,old,new):
    n=b.sizes
    rank=np.arange(len(old))-np.repeat(b.starts,n)
    k=rank<10
    q=np.repeat(np.arange(len(n)),n)[k]
    def order(v):return np.lexsort((b.d.item,-v,b.d.group))
    before=order(old)
    after=order(new)
    d=np.where(rank<10,1./np.log2(2.+rank),0.)
    def cap(left,right):
        other=np.empty_like(d);other[right]=d
        diff=np.zeros((len(n),10))
        diff[q,rank[k]]=d[k]-other[left[k]]
        return maximum(diff)
    return cap(before,after),cap(after,before)

def audit(train,test):
    checks=verify_formula()
    b,_,scores=test_scores()
    expected=train.groupby('day').eligible.mean().to_numpy()
    rec=[]
    for k in REFS:
        loss,gain=capacity(b,scores[k],scores['v209'])
        np.testing.assert_allclose(loss,test[k+'_risk'],atol=1.e-14,rtol=0.)
        for case,frac in [('all',1.),('one_third',1./3),('minimum_train_day',expected.min()),('maximum_train_day',expected.max())]:
            n=round(frac*len(loss))
            rec.append(dict(reference=k,case=case,assumed_eligible=n,observed_test=len(loss),
                    changed=int(np.sum(loss>1.e-14)),lower=-np.sort(loss)[-n:].mean(),upper=np.sort(gain)[-n:].mean(),
                    formula_comparisons=checks))
    t=pd.DataFrame(rec)
    t.to_csv(OUT/'label_bounds.csv',index=False)
    print(t.query("case=='one_third'").round(6).to_string(index=False),flush=True)
