"""The same fatigue need not affect every result equally on a near-complete list repeat."""
from v42.returning import np,ROOT,experiment,write
from v20.recent import previous,correction
from v21.fatigue import additions
from v45.catalog import variants as prior
from v46.protect import against45
OUT=ROOT/'results_v56/visibility'
SPEC={'primary':'visibility','development':'D0–2. In queries with >=97% previous overlap, never-viewed first items by previous pCTR had 0.83 of temperature-calibrated expected V45 normalized action mass, bottom items after #25 had 1.14. The corresponding numbers for partial repeats were 0.97 and 0.89. Lower ranks of the previous model have less normalized gain than expected in partial repeats. Current and previous pCTR ranks are both available without labels.',
      'rule':'On repeated lists reduce visibility advantage. Increase penalty for likely overlooked, low-pCTR items on partial refreshes. No previous model scores or clicks used. Only compare within 1h as V20. Two controls split both hypotheses.',
      'accept':'All, D0–2, D3, D4 and weighted late and all positive, D3 at least three folds improved.'}
def parts(b,a):
    p,ok,dt=previous(b,a)
    old=additions(a,p,ok,correction(b,a,p,ok,dt))[2]
    overlap=np.repeat(np.add.reduceat(ok.astype(float),b.starts)/b.sizes,b.sizes)
    exposure=np.interp(overlap,[.72,.92,.98],[0,.5,1.])
    age=np.interp(dt,[0,10,120,600,3600],[1,1,.92,.65,.1])
    s=a[p,16].astype(float)-.5
    first=ok*(a[:,8]==0)*exposure*age*(-.24*s-.045*(s>.469))
    second=old*(1-exposure)*np.interp(s,[-.5,0,.32,.49],[.37,.31,.12,0])
    return first,second
def variants(b,a,base):
    z=prior(b,a,base)['catalog']
    first,second=parts(b,a)
    return dict(visibility=z+first+second,reload=z+first,partial=z+second)
if __name__=='__main__':
    experiment('v56/visibility.py',SPEC,variants,OUT)
    against45(OUT,['visibility','reload','partial'])
