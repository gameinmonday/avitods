"""Constrain the V187 bag-of-words correction to avoid the two largest discount jumps."""
from v186.context import current,against,trial,ROOT,np,pd,write,digest
from v187.permuted import changes
from v197.cache import codes
OUT=ROOT/'results_v197/bounds'
NAMES=['inside','direct','box']
SPEC=dict(primary='inside',anchor='V183 expensive',sources={p:digest(ROOT/p) for p in ('v186/context.py','v187/units.py','v187/permuted.py','v197/cache.py')},
   motivation='Despite gains on five days, V187 reversed in the D0-only forecast of day 4. A single exchange at 1/2 or 10/11 has a discount jump above .28, larger than the changes in the interior. Before attributing the reversal, test a constraint on the V187 bag-of-words version which preserves numeric tokens and had the best direct contact contribution of the three.',
   rule='Keep first place and first-ten membership of V183. Sort positions 2–10 by V187 reordered. Controls permit changes through the boundary only for direct substitution by a cheaper matching product with another word order and positive prices, or restrict movements to positions 4–10.',
   gate='Positive D0–2, D3 with 3/5 groups, D4, late, all, weighted aggregate and late vs V183. Check D0-only transfer and contact effects. All dates already examined by V187.')
def options(b,a,x,base):
    proposal=base+changes(b,a,x)['reordered']
    def order(s):return np.lexsort((b.d.item,-s,b.d.group))
    rank=np.arange(len(base))-np.repeat(b.starts,b.sizes)
    def positions(o):
        r=np.empty_like(o)
        r[o]=rank
        return r
    old=order(base)
    before=positions(old)
    new=order(proposal)
    after=positions(new)
    def sort(bucket):
        r=np.lexsort((b.d.item,-proposal,bucket,b.d.group))
        return -positions(r).astype(float)
    def lock(head):
        bucket=np.where(before<head,before,np.where(before<10,head,before))
        result=sort(bucket)
        fixed=(before<head)|(before>=10)
        np.testing.assert_array_equal(result[fixed],-before[fixed])
        return result
    inside=lock(1)
    # A relative-price signal is about the other listing with the same words.
    # An unrelated challenger may pass through the interior, not through a locked edge.
    def cheaper(i,j):
        return (a[i,1]>0 and a[i,1]<a[j,1] and x[i,1]!=0 and x[i,1]==x[j,1] and x[i,0]!=x[j,0])
    revise=((before<10)!=(after<10))|((before==0)!=(after==0))
    membership=before<10
    fixed=before==0
    for q in np.flatnonzero(np.logical_or.reduceat(revise,b.starts)):
        l=b.starts[q];h=l+min(b.sizes[q],10)
        top=old[l];candidate=new[l]
        if cheaper(candidate,top):
            fixed[top]=False
        # Do not let a protected winner drop from the set.
        losing=[j for j in old[l:h][::-1] if after[j]>=10 and not fixed[j]]
        for i in new[l:h]:
            if before[i]<10:continue
            for j in losing:
                if cheaper(i,j):
                    membership[i]=True
                    membership[j]=False
                    losing.remove(j)
                    break
        chosen=np.flatnonzero(membership[l:l+b.sizes[q]])+l
        if not fixed[top]:
            # If the would-be winner was excluded, preserve the incumbent unless it was
            # itself directly displaced by this cheaper challenger.
            if not membership[candidate]:
                assert membership[top]
                fixed[top]=True
        assert len(chosen)==h-l
    direct=sort(np.where(fixed,0,np.where(membership,1,2)))
    np.testing.assert_array_equal(direct[fixed],0)
    return dict(inside=inside,direct=direct,box=lock(3))
def score(b,a,z):
    return options(b,a,codes()[b.d.rows],current(b,a,z)[0])
if __name__=='__main__':
    trial('v197/bounds.py',SPEC,OUT,score,NAMES)
    against(OUT,NAMES)
