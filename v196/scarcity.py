"""Price-side scarcity relative to an observed historical median and the current competitors."""
from v194.common import evaluate,digest
from v196.history import ROOT,np,side,OUT
NAMES=['combined','supply','pctr_gap']
SPEC=dict(primary=NAMES[0],controls=NAMES[1:],anchor='V183 expensive',
          sources={p:digest(ROOT/p) for p in ('v186/context.py','v194/common.py','v196/history.py','v196/early.py','v196/local.py')},
          development='D0–2 top 16 only. The available viewed items usually account for a tiny fraction of the category history, so exact prices are rarely identifiable. Scarcity and pCTR differential terms have consistent signs on the three dates and when comparing items within a small score gap. 143 initial diagnostics covering price and timing, then local discount-weighted checks.',
          hypothesis='If a historical median splits viewed offers approximately in half, a side underrepresented among the currently available competitors can be underrated. Compare that estimate to the imbalance predicted by all the other offers’ pCTR values to capture the direction of their collective preference.',
          group='Current search and shared category-history signature (count >=2, nonnegative hours, positive median). Require at least one hidden historical view, no more than half the total views already confirmed strictly above or below the median by visible items and at least four unseen priced offers. Use only those unseen offers for competitors and adjustments.',
          rule='For each unseen priced listing, x=tanh(log(price/median)/.25). B = fraction of other unseen offers below median minus fraction above median, ties 0. W computes B weighted by pCTR clipped .001..1, missing .01. Supply=.10*x*B, pctr_gap=clip(.60*x*(B-W),−.20,.20). Combined is their sum clipped to ±.25.',
          gate='Positive D0–2 aggregate, D3 with 3 of 5 positive groups, D4, late, total and both weighted summaries vs V183. Inspect direct contact, D0→4 and censored histories. Historical dates reused.')
def changes(b,a):
    d=side(b,a)
    def fill(x):
        v=np.zeros(len(a))
        v[d['pos']]=x
        assert np.isfinite(v).all() and not np.any(v[a[:,8]>0])
        return v
    x=np.tanh(d['log']/.25)
    supply=.10*x*d['bias']
    gap=np.clip(.60*x*(d['bias']-d['weighted']),-.20,.20)
    return dict(combined=fill(np.clip(supply+gap,-.25,.25)),supply=fill(supply),pctr_gap=fill(gap))
if __name__=='__main__':evaluate('v196/scarcity.py',SPEC,OUT,changes,NAMES)
