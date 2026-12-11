"""Exact expected difference of linear-gain NDCG at a fixed boundary under a mixture of independent 3-outcome models."""
import itertools
from v70.consensus import heads,signal,swap,experiment,write,ROOT,np,compare
OUT=ROOT/'results_v76/utility'
SPEC={'primary':'utility','anchor':'V67',
 'probability_model':'First draw one of the three V6 networks uniformly for a whole slate, then draw each item outcome independently from its P0, P1, P3. Exact dynamic programming of (#open including contacts, #contact) truncated at 10 on the other items. Enumerate the 9 joint outcomes of the compared pair. A zero ideal has zero difference.',
 'action':'Only when V67 does not exchange rank 10, compare 10 with ranks 11 and 12. At least five V3 votes, unique untied V12 endpoints and gap <=0.25. Require 2/3 networks and ensemble-average normalized expected gain ratio at least 1.07. Choose largest positive expected difference. Carry all later V59 adjustments intact.',
 'controls':'Use the same decision with unnormalized expected target, and require 6 ballots for the exact rule.',
 'gate':'Positive early, D3 (3/5 folds) and D4, upper and lower time blocks positive under original and shifted weights.'}
DISCOUNT=np.r_[0.,np.cumsum(1./np.log2(np.arange(2.,12.)))]
def expectation(p,starts,n,left,right):
    # Conditional distribution of total engaged and contacted among all other items.
    q=len(n);out=np.zeros((q,2))
    for j in range(0,q,640):
        idx=slice(j,j+640)
        pos=starts[idx];i=left[idx];k=right[idx];length=n[idx]
        h=np.zeros((len(pos),11,11));h[:,0,0]=1.
        for col in range(int(length.max())):
            at=pos+col
            mask=(col<length)&(at!=i)&(at!=k)
            if not np.any(mask):continue
            pr=p[np.where(mask,at,0)].astype(float)
            pr[~mask]=[1.,0.,0.]
            pr/=pr.sum(axis=1,keepdims=True)
            b=h*pr[:,1,None,None];c=h*pr[:,2,None,None]
            h*=pr[:,0,None,None]
            h[:,1:,:]+=b[:,:-1,:];h[:,-1,:]+=b[:,-1,:]
            h[:,1:,1:]+=c[:,:-1,:-1];h[:,-1,1:]+=c[:,-1,:-1]
            h[:,1:,-1]+=c[:,:-1,-1];h[:,-1,-1]+=c[:,-1,-1]
        np.testing.assert_allclose(h.sum(axis=(1,2)),1.,atol=1.e-12,rtol=0)
        u,v=np.ogrid[:11,:11]
        for li,y in enumerate([0,1,3]):
            for ri,z in enumerate([0,1,3]):
                if not y+z:continue
                ideal=DISCOUNT[np.minimum(10,u+int(y>0)+int(z>0))]+2.*DISCOUNT[np.minimum(10,v+int(y==3)+int(z==3))]
                r=np.einsum('ijk,jk->i',h,1./ideal)*p[i,li]*p[k,ri]
                out[idx,0]+=r*y;out[idx,1]+=r*z
    return out
def check():
    rng=np.random.default_rng(76)
    for n in [2,3,6,7]:
        p=rng.dirichlet([2.,1.,.5],size=n)
        new=expectation(p,*[np.array([k]) for k in (0,n,0,n-1)])[0]
        direct=np.zeros(2)
        for choice in itertools.product(range(3),repeat=n):
            y=np.array([0.,1.,3.])[list(choice)]
            ideal=np.sum(np.sort(y)[::-1]/np.log2(np.arange(n)+2))
            if ideal>0:direct+=y[[0,-1]]*np.prod(p[np.arange(n),choice])/ideal
        np.testing.assert_allclose(direct,new,atol=2e-13,rtol=0.)
    for state in [1,2]:
        p=np.zeros((35,3));p[:,state]=1.
        new=expectation(p,*[np.array([k]) for k in (0,35,3,18)])[0]
        np.testing.assert_allclose(new,1./DISCOUNT[10],rtol=1e-14)
def variants(b,a,base,v):
    p=heads(b)
    anchor=swap(b,b.v12,[p.mean(0)],1)
    core=v+signal(b,a)['affordable']
    z=core+(anchor-base)
    old_change=np.logical_or.reduceat(anchor!=b.v12,b.starts)
    order=b.order;score=b.v12[order];g=b.d.group[order]
    match=(g[1:]==g[:-1])&(score[1:]==score[:-1])
    ties=np.r_[False,match]|np.r_[match,False]
    parts=[]
    for offset in (10,11):
        q=np.flatnonzero(~old_change&(b.sizes>offset))
        i=b.starts[q]+9;j=b.starts[q]+offset
        l=order[i];r=order[j]
        votes=(b.d.raw[r]>b.d.raw[l]).sum(1)
        ok=~(ties[i]|ties[j])&(votes>=5)&(score[i]-score[j]<=.25)
        parts.append(np.column_stack([q[ok],l[ok],r[ok],votes[ok]]))
    q,l,r,votes=np.concatenate(parts).T
    keys=anchor.copy()
    # The positions in the raw arrays are not sorted by score.
    exact=np.stack([expectation(net,b.starts[q],b.sizes[q],l,r) for net in p])
    linear=p[:,:,1].astype(float)+3*p[:,:,2]
    naive=np.stack([linear[:,l],linear[:,r]],axis=2)
    def apply(pair,k):
        inc=(pair[:,:,1]>pair[:,:,0]).sum(0)
        lo,hi=pair.mean(axis=0).T
        valid=(inc>=2)&(hi>=1.07*lo)&(votes>=k)
        j=np.flatnonzero(valid)
        priority=np.lexsort((j,(lo-hi)[j],q[j]))
        sel=j[priority[np.unique(q[j][priority],return_index=True)[1]]]
        x=keys.copy()
        x[l[sel]]=keys[r[sel]];x[r[sel]]=keys[l[sel]]
        return core+(x-base)
    out=dict(utility=apply(exact,5),linear=apply(naive,5),strict=apply(exact,6))
    write(OUT/f'coverage_{b.d.name}.json',dict(pairs=len(q),different=int(np.count_nonzero(out['utility']!=out['linear'])),
        searches={k:int(np.logical_or.reduceat(x!=z,b.starts).sum()) for k,x in out.items()}))
    return out|{'v67':z}
if __name__=='__main__':
    check()
    experiment('v76/utility.py',SPEC,variants,OUT)
    compare(OUT,['utility','linear','strict'])
