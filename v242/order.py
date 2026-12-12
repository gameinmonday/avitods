"""Chronological evaluation of confidence weighting with disjoint listing subsamples."""
from v242.early import ROOT,directions
from v240.rules import order
from v241.compare import run
from v233.base import np,digest,write
OUT=ROOT/'results_v242/order'
NAMES=['demand','shrink','firm','mean','strict']
SPEC=dict(primary='shrink',alternatives=NAMES,anchor='V225 and V240 demand',
    inputs={k:digest(ROOT/k) for k in ('v240/peers.cpp','v240/build.py','v240/rules.py','v240/screen.py',
             'v241/compare.py','v242/views.py','v242/early.py','results_v242/early/screen_summary.csv')},
    schedule='As in V240. Partition the archive by bit 63 of the hashed historical item ID and repeat with bit 62. Within each of the two partitions, the two halves contain disjoint listing histories. Rebuild lexical retrieval, contextual pCTR and prices per half. Features for the current impression stay unchanged.',
    rule='Keep all V240 signs. Give one vote to the entire archive and one for each of the four half-archive corrections with the same sign as V240. Set the magnitude to .10 times the fraction of supporting votes among five. Reorder places 2 through 10.',
    controls='Firm requires two additional agreeing votes and no contradiction. Mean averages all five signed predictions. Strict also accepts previously missing actions only when all four half-archive signs agree.',
    development='Screened nine directions at the original 0.10 step on D0–2 only. Shrink was the only alternative ahead of V240 on pooled early dates, with +193.97 vs +152.58 x 1e-6 from V225 and a direct contact term of +22.77 vs +8.55. It was ahead on D0 and D2, behind on D1. Firm has the next strongest direct term.',
    gate='Assess incremental gains above V240 for early, D3 (3/5 groups), D4, late, all, weighted late/all, D0-to-D4 and contacts. Check censored masks if promising. Reused dates.')

def score(b,a,s,gap=False):
    key='gap' if gap else str(b.d.name)
    terms=directions(key,a)
    pred=order(b,s,{k:.1*terms[k] for k in NAMES})
    profile={}
    for k,j in pred.items():
        updated=j!=pred['demand']
        assert np.all(j[updated]<0) and np.all(j[updated]>-10)
        profile[k]=dict(queries=int(np.logical_or.reduceat(updated,b.starts).sum()),
            positions=int(updated.sum()),corrections=int((terms[k]!=0).sum()))
    write(OUT/f'coverage_{key}.json',profile)
    return pred

if __name__=='__main__':run('v242/order.py',SPEC,OUT,score,NAMES)
