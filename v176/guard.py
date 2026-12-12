"""Use contact utility from the three V6 seeds to review moves induced by V171 specific."""
from v171.contrast import OUT as PRIOR,Visit,pairs,contrast,torch
from v70.consensus import heads
from v164.context import ROOT,np,pd,digest,trial,against,current,PreparedNDCG,write
OUT=ROOT/'results_v176/guard'
NAMES=['majority','strict','rescue']
SPEC=dict(primary='majority',anchor='V161 repeated',sources={p:digest(ROOT/p) for p in ('v171/contrast.py','v168/recover.py','v70/consensus.py')},
 motivation='V171 lost direct contact utility under partial histories. Estimate expected discounted contact change of a whole proposed permutation with three frozen V6 models. Veto the whole adjustment in this query if the predicted contact change is unfavorable.',
 rules='Majority requires at least two of three nonnegative changes. Strict requires all three. Rescue only blocks unanimously negative changes. No reweighting of V161 or the V171 head.',
 gate='Positive early, D3 with 3 parts, D4, late, all, weighted all and late. Positive direct contacts. Check full gap and incomplete cases. Exploratory dates.')
def guard(b,base,proposed,prob):
    assert prob.shape==(3,len(base),3)
    pos=np.arange(len(base))-np.repeat(b.starts,b.sizes)
    discount=np.where(pos<10,1./np.log2(pos+2),0.)
    def weight(s):
        order=np.lexsort((b.d.item,-s,b.d.group))
        d=np.empty_like(s,dtype=float);d[order]=discount
        return d
    movement=weight(proposed)-weight(base)
    utility=np.add.reduceat(prob[:,:,2].astype(float)*movement[None,:],b.starts,axis=1)
    ok=(utility>=-1.e-15).sum(0)
    return {k:np.where(np.repeat(ok>=votes,b.sizes),proposed,base) for k,votes in zip(NAMES,[2,3,1])}
class Check(Visit):
    def __call__(self,b,a,z):
        base=current(b,a,z)[0]
        proposed=super().__call__(b,a,z)['specific']
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y);ok=m.ideal>0
        old=pd.read_csv(PRIOR/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
        np.testing.assert_array_equal(m.per_query(proposed)[ok],old.loc[m.group_ids[ok],'specific'])
        d=guard(b,base,proposed,heads(b))
        write(OUT/f'coverage_{b.d.name}.json',{k:int(np.logical_or.reduceat(v!=base,b.starts).sum()) for k,v in d.items()})
        return d
if __name__=='__main__':
    torch.set_num_threads(1)
    trial('v176/guard.py',SPEC,OUT,Check(),NAMES)
    against(OUT,NAMES)
