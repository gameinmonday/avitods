"""Residual signal of near-synchronised publication within one slate."""
from v82.protect import ROOT,baseline,write,changes,np,evaluate
from v19.bench import array
OUT=ROOT/'results_v102/burst'
NAMES=['burst','different','unseen']
SPEC=dict(primary='burst',anchor='V81',diagnosis='V81 top16 on D0-D2 still overestimates same-slate neighbours with publication ages within 39 seconds. Ratios of actual normalized gain to softmax allocation 0.76 under 3s, 0.47 3-17s, 0.57 17-39s, 0.91 39-103s. Historical diagnosis after other experiments.',
   rule='Reduce score by 0.30 at distances up to 30 seconds, linear taper to 0 at 90s. Half change on quantized equal ages and on seen items. Controls: suppress all equal-age effects, suppress all viewed listings.',
   gate='Early, all, late, D3 with 3/5 parts and D4 positive, also weighted late and all. Then stress and embargo checks.')
def effects(a,shape):
    sec=np.expm1(np.nan_to_num(shape[:,0].astype(float),nan=12.))*60.
    seen=a[:,8]>0
    bulk=-.30*np.interp(sec,[30.,90.],[1.,0.])
    scale=1-.5*seen
    time=1-.5*(sec==0)
    return dict(burst=bulk*scale*time,different=bulk*scale*(sec>0),unseen=bulk*time*~seen)
def variants(b,a,base,v):
    z,_=baseline(b,a,base,v)
    w=z+changes(b.d.group,a)[0]['two_days']
    ds=effects(a,array(b,'offer_shape','v2/cache'))
    return dict(v67=z,v81=w,**{k:w+d for k,d in ds.items()})
if __name__=='__main__':evaluate('v102/burst.py',SPEC,variants,OUT,NAMES)
