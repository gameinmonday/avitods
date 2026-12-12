"""Reallocate V225 scores after a location-specific veto, then restore V235 unchanged."""
from v255.counter import OUT as HOME,NAMES,score,read,national,clusters,gates,recompute,shifts,devices
from v255.order import ROOT,np,pd,digest,write,report,direct
OUT=HOME/'order'
SPEC=dict(primary='premium',alternatives=NAMES,anchor='V248 penalty',
    sources={k:digest(ROOT/k) for k in ('v240/peers.cpp','v240/build.py','v240/rules.py','v255/market.py',
         'v255/features.py','v255/cluster_index.py','v255/cluster_screen.py','v255/counter.py',
         'v248/stack.py','v250/base.py','results_v255/counter/early/summary.csv')},
    schedule='D0 opposite query text fold, D1 D0, D2 D0-1, D3 and D4 D0-2, gap D0.',
    motivation='Subtracting .10 after the final ranking can demote V248 winners that were never boosted by V240. Remove a bonus inside the original mechanism instead. Additional analysis after inspecting the unclustered and clustered V255 families. Historical dates heavily reused.',
    rule='Use the local low price and high relative pCTR condition already screened, with the local premium above the matched-market median. If the national V240 correction is positive, suppress that bonus. Recompute the exact positions 2–10 by the original V240 procedure, allocate V225 scores by position, then reapply the frozen V235 penalty to the same rows. The last step may change a few winners and members.',
    controls='Undo uses the local quartiles without the market premium. Covered only needs five local peers. Triple requires aligned V240, local and cluster low-price/high-pCTR tests.',
    development='On D0–2 premium led the four choices, +39.86 x 1e-6 from V248, contacts +6.75 and positive on all three dates. Two winners and four membership replacements. No new weights.',
    gate='Assess net gains over V248 in early, D3 with 3/5 groups, D4, late, all, weighted late/all and D0 to D4. Inspect contacts and masks. Exploratory, not a new independent holdout.')

def checked(b,a,s,gap):
    p=score(b,a,s,gap)
    rank=np.arange(len(s))-np.repeat(b.starts,b.sizes)
    before=np.lexsort((b.d.item,-s,b.d.group))
    position=np.empty(len(s),int)
    position[before]=rank
    coverage={}
    for k,val in p.items():
        after=np.lexsort((b.d.item,-val,b.d.group))
        shift=(before!=after)&(rank<10)
        coverage[k]=dict(queries=int(np.logical_or.reduceat(shift,b.starts).sum()),
            positions=int(shift.sum()),winners=int((after[b.starts]!=before[b.starts]).sum()),
            replacements=int(((rank<10)&(position[after]>=10)).sum()))
    key='gap' if gap else str(b.d.name)
    write(OUT/f'coverage_{key}.json',coverage)
    return p

if __name__=='__main__':
    report('v255/rebuild.py',SPEC,OUT,NAMES,checked)
    direct(OUT,NAMES)
