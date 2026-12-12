"""Test a notch for exact user median prices conditional on other seen offers."""
from v105.history import ROOT,anchor,run,np
OUT=ROOT/'results_v106/median'
NAMES=['surprise','notch','nearby','lower_tail']
SPEC=dict(primary='surprise',anchor='V102 different',
        hypothesis='V102 D0–2 V81 softmax diagnostics: normalized gain was about 0.85 of expectation at the exact median among unviewed offers, 1.10 just below it. Common prices can match the user budget accidentally. Use expected fraction matching that exact price under a random listing from this search, so that rare exact matches get little penalty.',
        formula='Unseen offers, median price and category views known. Discount exact matches by .15 scaled to 1 at a 10 percent prevalence among competing candidates; half strength for singleton reference. Controls: flat penalty, favour nearby substitutes, penalise only the extreme lower tail. No added outcomes.',
        gate='Early, D3 3/5, D4, late and pooled positive vs V102. Require shifted late and all positive then both stress tests.')
def effects(b,a):
    median=a[:,13];p=a[:,1]
    valid=(a[:,8]==0)&(median>0)&(p>0)&(a[:,9]>0)&np.isfinite(median)
    exact=(p==median)&valid
    count=np.zeros(len(p))
    idx=np.flatnonzero(exact)
    key=(b.d.group.astype('uint64')<<np.uint64(32)) + p.view('uint32')
    ids,freq=np.unique(key,return_counts=True)
    count[idx]=freq[np.searchsorted(ids,key[idx])]-1
    sat=np.minimum(1.,10.*count/np.maximum(1,a[:,15]-1.))
    scale=np.interp(a[:,9],[1.,3.],[.5,1.])
    away=np.nan_to_num(a[:,14].astype(float))
    lower=np.clip((-away-1.6)/1.2,0,1.)
    return dict(surprise=np.where(exact,-.15*sat*scale,0.),notch=-.13*exact,
                nearby=.09*valid*~exact*np.exp(-np.abs(away)/.15),lower_tail=-.10*lower*valid)
def variants(b,a,base,v):
    z,w,w102=anchor(b,a,base,v)
    return dict(v67=z,v81=w,v102=w102,**{k:w102+col for k,col in effects(b,a).items()})
if __name__=='__main__':run('v106/median.py',SPEC,variants,OUT,NAMES)
