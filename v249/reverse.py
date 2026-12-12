"""Partial reversion to the pCTR ordering on shared offers, after V248."""
from v249.shared import ROOT, np, read, NAMES as FIELDS, digest
from v250.base import report
from v233.base import middle

OUT = ROOT / 'results_v249/reverse'
NAMES = ['rebound','inside','shared','both','strong','same_query','innovation']
SPEC = dict(primary='rebound',anchor='V248 penalty',
    source={p: digest(ROOT/p) for p in ['v249/shared.py','v249/screen.py','v250/base.py','results_v249/screen/all.csv']},
    motivation='Compare slates of at least two identical items whose prices are unchanged at a positive level. '
               'In V225 top-ten choice residuals, the relative loss in standing has a positive residual on each '
               'of D0-2. The pooled z=2.26 is exploratory. The same query variable is weakly positive but sparse.',
    rule='Add .15 times the weighted share of earlier shared sets in which this item ranked above its current '
         'position on the identical subset. Controls limit changes to 2-10, prefer larger overlaps, '
         'partially undo gains too, change only the same search phrase, or use a linear pCTR innovation.',
    gate='No search on the five previously used dates. Require positive early, late, D3 (>=3 parts), D4, '
         'weighted and unweighted, full gap, contacts and history loss. Check the number of affected slates.')


def adjustments(raw):
    t = dict(zip(FIELDS,raw.T.astype(float)))
    d = .15*t['demotion']
    return dict(rebound=d, shared=d*(t['support']>=2), both=d-.15*t['promotion'],
                strong=d*t['confidence'],same_query=.15*t['same_query'],
                innovation=-.25*t['change'].clip(-.6,.6))


def predict(b, a, s, gap):
    v = adjustments(read('gap' if gap else str(b.d.name)))
    f = {name: s+x for name,x in v.items()}
    f['inside'] = middle(b,s,v['rebound'])
    return {name:f[name] for name in NAMES}


if __name__ == '__main__':
    report('v249/reverse.py',SPEC,OUT,NAMES,predict)
