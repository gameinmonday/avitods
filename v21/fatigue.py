"""Model repeated exposure only for listings that were not already viewed on a previous date."""
import numpy as np
from v20.recent import previous,correction,ROOT,array,run
SPEC=dict(primary='selective', selection='One fixed extension and its two main ablations. Develop on D0-2, compare against V15 and V20 on D3-4.',
          clock='V20 previous comparison, only earlier age buckets on same day, same item and same prior views count.',
          motivation='On D0-2 V15 overestimates repeated items mostly if pCTR stays close, previous item views are absent and both lists have 16–35 items. Quantiles inspected on D0–2.',
          formula='V20 time-aware penalty scaled for prior interest, amount of change in pCTR, list length and multiple earlier impressions.',
          gate='All-day positive vs V15, days3+4 separately positive vs V15, at least three fold wins on D3, late primary V11 positive. Check deltas vs V20 separately.')

def additions(a,prev,valid,penalty):
    # Prior views in another-day history can indicate genuine repeat interest.
    prior=np.where(a[:,8]>0,0.,1.)
    # Small changes mean the listing appeared in a comparable context.
    change=np.abs(np.log((a[:,0].astype(float)+.001)/(a[prev,0]+.001)))
    stable=np.interp(change,[0,.005,.03,.10,.25,.5],[1.28,1.22,1.,.72,.44,.28])
    typical=(a[:,15]>=16)&(a[:,15]<=35)&(a[prev,15]>=16)&(a[prev,15]<=35)
    weight=np.where(typical,1.,.5)
    twice=1.+.18*valid[prev]
    return penalty*prior,penalty*prior*stable,penalty*prior*stable*weight*twice

def variants(b,base):
    a=array(b)
    prev,valid,dt=previous(b,a)
    penalty=correction(b,a,prev,valid,dt)
    clean,stable,selective=additions(a,prev,valid,penalty)
    return dict(no_prior_views=base+clean,context=base+stable,selective=base+selective)

if __name__=='__main__':
    run(__file__,ROOT/'results_v21/fatigue',SPEC,variants)
