"""Evaluate whether a locally isolated price is more useful than an ordinary percentile."""
from v82.protect import ROOT,baseline,write,changes,np,evaluate
from v19.bench import array
OUT=ROOT/'results_v104/salience'
NAMES=['salience','isolation','tails','relative']
SPEC=dict(primary='salience',anchor='V81',
  diagnosis='V102 first 3 dates. V81 top 16 underallocates normalized gains for isolated prices (>0.2 log units to nearest neighbour) and both tails of log price relative to the slate, especially high-price outliers. A high percentile with ordinary absolute z appears overvalued.',
  rule='Price salience is the equally weighted mean of a saturating local isolation (20-50% relative price difference) and the standardized log-price tail beyond 0.8 standard deviations. Cap score gain at 0.12, omit price <=10 and slates shorter than 8. Controls separate both effects and net out percentile from tail score.',
  gate='Early, all, late, D3 with 3/5 parts and D4 positive, weighted late and all. Then stress and embargo checks.')
def effects(a,sh):
    active=(a[:,1]>10)&(a[:,15]>=8)
    gap=np.nan_to_num(sh[:,10].astype(float))
    z=np.abs(a[:,24].astype(float))
    unusual=np.interp(z,[.8,2.3],[0.,1.])
    isolated=np.interp(gap,[.10,.45],[0.,1.])
    top=np.clip(2.*np.abs(a[:,23].astype(float)-.5)-.5,0,.5)*2.
    return {k:.12*active*d for k,d in dict(salience=(unusual+isolated)*.5,isolation=isolated,tails=unusual,relative=unusual-top).items()}
def variants(b,a,base,v):
    z,_=baseline(b,a,base,v)
    w=z+changes(b.d.group,a)[0]['two_days']
    ds=effects(a,array(b,'offer_shape','v2/cache'))
    return dict(v67=z,v81=w,**{k:w+d for k,d in ds.items()})
if __name__=='__main__':evaluate('v104/salience.py',SPEC,variants,OUT,NAMES)
