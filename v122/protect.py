"""Constrain the V118 downweighting according to how much earlier evidence V109 gave the row."""
from v114.ablate import decompose,ROOT,run,np,against,pd,write
from v118.skip import adjustment
from v112.verify import actions
OUT=ROOT/'results_v122/protect'
NAMES=['podium','winner','cutoff']
SPEC=dict(primary='podium',anchor='V109 veto',motivation='V118 intermittent improves each date but loses strength with the wider D0→D4 split. Keeping the start of the original ranking fixed can reduce sensitivity to earlier calibrated scores, as the normalized discount falls most steeply at the very top.',
  rule='A negative correction never increases an item score. Exempt all V109 top three rows. Controls retain only the first or the first nine. Raw scores unchanged for protected rows, apply the same independent V118 correction elsewhere. No tuning with the gap labels.',
  gate='Early, D3 with 3+ folds, D4, all, late and weighted all and late positive vs V109. Subsequently stress and gap checked separately. Reused dates.')
def protect(b,z,delta):
    top=np.lexsort((b.d.item,-z,b.d.group))
    rank=np.empty(len(z),int)
    rank[top]=np.arange(len(z))-np.repeat(b.starts,b.sizes)
    assert np.all(delta<=0.)
    return {k:z+np.where(rank<n,0.,delta) for k,n in zip(NAMES,[3,1,9])}
class Trial:
    def __init__(self):self.parts=[]
    def __call__(self,b,a,base,v):
        anchors,_=decompose(b,a,base,v)
        z=anchors['v109'];delta=adjustment(b,a)
        out=dict(intermittent=z+delta,**protect(b,z,delta))
        self.parts.extend(actions(b,dict(v109=z,**out)))
        return anchors|out
if __name__=='__main__':
    fn=Trial()
    run('v122/protect.py',SPEC,fn,OUT,NAMES)
    against(OUT,NAMES)
    pd.DataFrame(fn.parts).to_csv(OUT/'actions.csv',index=False)
    f=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    old=pd.read_csv(ROOT/'results_v118/chain/per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    np.testing.assert_array_equal(old.loc[f.query_index,'intermittent'],f.intermittent)
