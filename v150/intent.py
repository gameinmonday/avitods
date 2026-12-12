"""Check complements between a rental price and an uninflected compatibility mention."""
from v149.reference import ROOT,np,pd,write,digest,trial,parent,against
from v148.trial import OUT as RENTAL,changes
from v149.opaque import OUT as OPAQUE
OUT=ROOT/'results_v150/combination'
NAMES=['both','rental','cheap']
SPEC=dict(primary='both',anchor='V146 separate',source={p:digest(ROOT/p) for p in ['v149/reference.py','v148/rental.py','v149/opaque.py']},
   hypothesis='A compatibility mention and a rental price can identify different kinds of false positives. Combine V149 strong with V148 intent, testing their incremental value vs V146 after both were observed on these dates.',
   rule='Sum the two original corrections. Compare with V148 intent or cheap alone on top of V146. No new coefficients.',
   gate='Positive early, D3 (3/5 parts), D4, all and late weighted and unweighted vs V146. Require nonnegative direct contacts, temporal and missing history checks. Reused dates.')
def offsets(b,a,x,offers,asks):
    direct=np.repeat(np.logical_or.reduceat(x==1,b.starts),b.sizes)
    other=-.30*(direct&(x%4==3)&(a[:,8]==0))
    rental=changes(b,a,offers,asks)
    return dict(both=rental['intent']+other,rental=rental['intent'],cheap=rental['cheap'])
def predict(b,a,z):
    v146,role,code=parent(b,a,z)
    x,offers,asks=[np.load(p,mmap_mode='r')[b.d.rows] for p in [OPAQUE/'train.npy',RENTAL/'offers.npy',RENTAL/'asks.npy']]
    d=offsets(b,a,x,offers,asks)
    write(OUT/f'coverage_{b.d.name}.json',{k:dict(rows=int((v!=0).sum()),queries=int(np.logical_or.reduceat(v!=0,b.starts).sum())) for k,v in d.items()})
    return {k:v146+v for k,v in d.items()}
if __name__=='__main__':
    trial('v150/intent.py',SPEC,OUT,predict,NAMES)
    against(OUT,NAMES)
