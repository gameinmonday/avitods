"""Distinguish a change of top-ten membership from an in-set reordering."""
from v176.guard import heads,Visit,PRIOR,torch
from v164.context import ROOT,np,pd,digest,trial,against,current,PreparedNDCG,write
OUT=ROOT/'results_v178/edge'
NAMES=['border','veto','protect']
SPEC=dict(primary='border',anchor='V161 repeated',sources={f:digest(ROOT/f) for f in ('v171/contrast.py','v177/anchors.py','v176/guard.py')},
  motivation='The V177 ordering protects a viewed winner, but replacing a listing around rank ten can displace contacts. Use class probability estimates to check the membership change alone. Keep order adjustments even after a rejected replacement.',
  rule='Pin the first item only if previously viewed. Accept the change in top ten membership if the sum of contact probabilities is nondecreasing under two or more V6 seeds. Control veto uses one seed of support. Control protect requires unanimous support.',
  gate='Positive early, D3 with 3 parts, D4, all, late and weighted all and late vs V161. Review contact gains, partial history and gap. Historical dates extensively reused.')
def edge(b,a,base,proposed,prob):
    rank=np.arange(len(base))-np.repeat(b.starts,b.sizes)
    old=np.lexsort((b.d.item,-base,b.d.group))
    before=np.empty_like(old)
    before[old]=rank
    pin=(before==0)&(a[:,8]>0)
    new=np.lexsort((b.d.item,-proposed,~pin,b.d.group))
    after=np.empty_like(old)
    after[new]=rank
    change=(after<10).astype(int)-(before<10)
    assert not np.any(pin&(after!=0))
    np.testing.assert_array_equal(np.add.reduceat(change,b.starts),0)
    credit=np.add.reduceat(prob[:,:,2].astype(float)*change[None,:],b.starts,axis=1)
    votes=(credit>=-1.e-15).sum(0)
    keep=np.lexsort((b.d.item,-proposed,~pin,before>=10,b.d.group))
    assert np.all(before[keep[rank<10]]<10)
    accepted=np.empty_like(base)
    rejected=np.empty_like(base)
    accepted[new]=-rank;rejected[keep]=-rank
    return {k:np.where(np.repeat(votes>=n,b.sizes),accepted,rejected) for k,n in zip(NAMES,[2,1,3])}
class Check(Visit):
    def __call__(self,b,a,z):
        base=current(b,a,z)[0]
        proposed=super().__call__(b,a,z)['specific']
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y);ok=m.ideal>0
        old=pd.read_csv(PRIOR/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
        np.testing.assert_array_equal(m.per_query(proposed)[ok],old.loc[m.group_ids[ok],'specific'])
        return edge(b,a,base,proposed,heads(b))
if __name__=='__main__':
    torch.set_num_threads(1)
    trial('v178/edge.py',SPEC,OUT,Check(),NAMES)
    against(OUT,NAMES)
