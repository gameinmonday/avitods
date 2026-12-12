"""Determine the direction of a comparison sequence from visible, pre-show timestamps."""
from v194.common import evaluate,digest
from v194.interval import np,ROOT,OUT,timing

NAMES=['sequence','following','preceding']
SPEC=dict(primary='sequence',anchor='V183 expensive',
          sources={p:digest(ROOT/p) for p in ('v186/context.py','v194/common.py','v194/interval.py','v194/early.py')},
          development='Top 16, D0–2 only. The normalized target on already viewed items preceded within 600s by a view of another item was 93.83 vs 73.82 expected. For viewed items followed by another known view in 600s, 100.71 vs 114.95 expected. Direction consistent across the three development dates. Many bins explored.',
          hypothesis='If consecutive item clicks come in groups, a later item may be more likely to remain under consideration than the one the buyer left. The gap to another recorded view is only an upper bound on inter-click time, not measured dwell time.',
          rule='Use only previously viewed items within this slate. Round the supplied view lags to seconds. For a strict 1..600 second gap from another item add .18 to the later item. For a subsequent known item or logical category view within 1..600 seconds subtract .12. A listing may receive both. Two controls separate the contributions.',
          gate='Positive D0–2 aggregate, D3 with 3 of 5 positive groups, D4, late, total and both weighted summaries vs V183. Inspect direct contact, D0→4 and censored histories. Historical dates reused.')
def changes(b,a):
    d=timing(b,a)
    following=.18*(d['earlier']<=600.)
    preceding=-.12*(d['later']<=600.)
    assert not np.any((following+preceding)[~d['viewed']])
    return dict(sequence=following+preceding,following=following,preceding=preceding)
if __name__=='__main__':evaluate('v194/compare_views.py',SPEC,OUT,changes,NAMES)
