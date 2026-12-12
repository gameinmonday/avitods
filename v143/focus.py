"""Prioritize fresh choices for focused requests and maintain category interest on rewrites."""
from types import SimpleNamespace
from v143.signal import ROOT,OUT,np,context
from v138.cache import trial,digest,write,group_starts,OUT as CACHE

NAMES=['intent','focused','loyalty']
SPEC=dict(primary='intent',anchor='V109 veto',
    source={x:digest(ROOT/x) for x in ['v143/signal.py','v143/probe.py','v118/trajectory.py','v20/recent.py']},
    hypothesis='High historical category share suggests sustained focus. When the text repeats the buyer may want other listings. When text changes the buyer may still favor the earlier logical category.',
    development='D0-2 only. On linked unchanged requests with over 60% historical view share, weighted action mass on unviewed repeats was 270.46, expected 301.00. Changed queries with item history share >25pp below their slate mean had 0.77 vs 2.30. Small subset. No clear general shift to a more represented group when its share of offers grows.',
    links='Use the closest V118 link in the same date. Require positive user history and strictly ascending listing age with consistent elapsed time for all shared IDs. No identity assumption.',
    rule='Exclude previously viewed items. On unchanged queries with a fresh unviewed choice penalize overlapping items by up to .18 for view share .25 to .75, scaled by category views/(category views + 3). When query changes penalize low historical share relative to the earlier slate mean by up to .16 over .30 share, if offers on both sides of or at that mean are available in a mixed current slate.',
    controls='Focused and loyalty contributions separately. Their active slates are disjoint.',
    gate='Early, D3 including at least three winning folds, D4, late and overall, shifted late and overall positive vs V109. Assess direct contact contribution, stress and temporal gap before release. Reused dates.')


def changes(b,a,**kwargs):
    d=context(b,a,**kwargs)
    i=d['pos'];q=d['group']
    usable=d['trusted']&~d['seen']
    fresh=np.bincount(q,weights=(usable&~d['repeat']),minlength=len(b.starts))>0
    repeated=usable&~d['changed']&d['repeat']&fresh[q]
    n=np.nan_to_num(a[i,9].astype(float),nan=0.)
    degree=np.interp(d['share'],[.25,.75],[0,1])*(n/(n+3))
    focused=np.zeros(len(a))
    focused[i]=-.18*degree*repeated
    ref=d['share']-d['contrast']-d['activity']
    comparable=np.bincount(q,weights=usable&(d['share']>=ref-1e-8),minlength=len(b.starts))>0
    lower=usable&d['changed']&d['mixed']&comparable[q]&(d['share']<ref-1e-8)
    loyalty=np.zeros(len(a))
    loyalty[i]=-.16*np.clip((ref-d['share'])/.30,0.,1.)*lower
    assert not (np.logical_or.reduceat(focused!=0,b.starts)&np.logical_or.reduceat(loyalty!=0,b.starts)).any()
    return dict(intent=focused+loyalty,focused=focused,loyalty=loyalty)


def cover(b,edits):
    return {k:dict(rows=int((d!=0).sum()),queries=int(np.logical_or.reduceat(d!=0,b.starts).sum())) for k,d in edits.items()}


def scoring(b,a,z):
    d=changes(b,a)
    write(OUT/f'coverage_{b.d.name}.json',cover(b,d))
    return {k:z+x for k,x in d.items()}


def test_coverage():
    def col(k):
        return np.load(ROOT/f'cache/{k}_test.npy',mmap_mode='r')
    g,d,a=map(col,['g','day','X'])
    checks={}
    for day in np.unique(d):
        ix=np.flatnonzero(d==day)
        starts=group_starts(g[ix])
        b=SimpleNamespace(d=SimpleNamespace(name='test',rows=ix,group=g[ix]),starts=starts,sizes=np.diff(np.r_[starts,len(ix)]))
        checks[str(day)]=cover(b,changes(b,a[ix]))
    write(OUT/'coverage_test.json',checks)


if __name__=='__main__':
    if not (CACHE/'manifest.json').exists():
        raise RuntimeError('Build the frozen V138 forecasts first.')
    test_coverage()
    trial('v143/focus.py',SPEC,OUT,scoring,NAMES)
