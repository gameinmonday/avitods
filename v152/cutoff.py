"""Learn a bounded correction on past slates, but pin the leading items of V150."""
from v151.learner import Fit,ROOT,np,pd,torch,trial,against,digest,write
from v151.context import current
OUT=ROOT/'results_v152/protect'
NAMES=['podium','preserve9','winner']
SPEC=dict(primary='podium',anchor='V150 both',network=digest(ROOT/'v151/learner.py'),base=digest(ROOT/'v151/context.py'),
    hypothesis='Many small gains were outweighed by fewer large losses in V151. Keeping the original leaders may better preserve the first-place discount.',
    rule='Start from V151 context, score only remaining items after locking top 3, top 9 or top 1 by V150. Ensure all locked items stay in front with no ties. The training process is unchanged.',
    gate='Positive D2,D3 (3/5),D4,all,late,weighted all and late vs V150. Review actions and stress. Reused dates.')
def protect(b,base,raw,top):
    order=np.lexsort((b.d.item,-base,b.d.group))
    protected=np.zeros(len(base),bool)
    protected[order]=(np.arange(len(base))-np.repeat(b.starts,b.sizes))<top
    # Keep base scores at every locked position. Shift the remainder as one block so their order is untouched.
    bound=np.minimum.reduceat(np.where(protected,base,np.inf),b.starts)
    best=np.maximum.reduceat(np.where(protected,-np.inf,raw),b.starts)
    delta=np.maximum(0.,best-bound+1.e-7)
    result=np.where(protected,base,raw-np.repeat(delta,b.sizes))
    idx=np.lexsort((b.d.item,-result,b.d.group))
    np.testing.assert_array_equal(order[protected[order]],idx[protected[order]])
    return result
class Cut(Fit):
    def models(self,day):
        import v151.learner as learner
        old=learner.OUT
        learner.OUT=OUT
        try:return super().models(day)
        finally:learner.OUT=old
    def __call__(self,b,a,z):
        base=current(b,a,z)[0]
        raw=super().__call__(b,a,z)['context']
        from evaluate import PreparedNDCG
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        valid=m.ideal>0
        ref=pd.read_csv(ROOT/'results_v151/accessory/per_query.csv.gz',float_precision='round_trip').set_index('query_index')
        np.testing.assert_array_equal(ref.loc[m.group_ids[valid],'context'],m.per_query(raw)[valid])
        return {k:protect(b,base,raw,n) for k,n in zip(NAMES,[3,9,1])}
if __name__=='__main__':
    torch.set_num_threads(1)
    trial('v152/cutoff.py',SPEC,OUT,Cut(),NAMES)
    against(OUT,NAMES)
