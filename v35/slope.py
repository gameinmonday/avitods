"""Estimate cheap vs premium intent from the dependence of pCTR and price within a single list."""
import numpy as np
from v33.exposure import ROOT,run
OUT=ROOT/'results_v35/slope'
SPEC={'primary':'slope','hypothesis':'In days 0–2, observed normalized target vs 0.6-softmax V30 for the four most expensive rows is 0.68 when price-pCTR rank correlation is -0.7..-0.5, versus 1.22 at +0.3..+0.5. Reverse for four cheapest. Reweight relative price in the direction of this within-search slope.',
      'formula':'Leave out each item when estimating slope. Centered rank products *12. Shrink small lists and correlations <=0.10. Allow small default negative slope and use symmetric price ranks. Clip to 0.32.',
      'control':'Include own price and pCTR in estimate. Third version restricts to strong absolute slopes.',
      'decision':'Positive both late dates and at least 3/5 D3 folds, overall and V11-weighted uplift on late and overall. Diagnostics share dates with earlier experiments.'}
def variants(b,a,base):
    def rp(v):return np.repeat(v,b.sizes)
    def cen(x):return x-rp(np.add.reduceat(x,b.starts)/b.sizes)
    price=cen(a[:,23].astype(float))
    popularity=cen(a[:,16].astype(float))
    prod=12*price*popularity
    n=rp(b.sizes)
    total=rp(np.add.reduceat(prod,b.starts))
    alone=(total-prod)/np.maximum(n-1,1)
    slope=total/n
    def apply(x,margin):
        x=x+.075
        cov=np.sign(x)*np.maximum(np.abs(x)-margin,0.)
        return np.clip(.98*price*cov*np.clip((n-7)/20,0,1),-.32,.32)
    return dict(slope=apply(alone,.1),inclusive=apply(slope,.1),strong=apply(alone,.28))
if __name__=='__main__':run('v35/slope.py',SPEC,variants,OUT)
