"""Distinguish an assortment shift from apparent continuation on a similar price range."""
from types import SimpleNamespace
import hashlib
from v103.transition import OUT,ROOT,np,baseline,changes,infer,write
from v82.protect import evaluate
from evaluate import group_starts

NAMES=['progression','range','paging']
SPEC={'anchor':'V81 two_days','primary':NAMES[0],'controls':NAMES[1:],
      'development':'D0-2 exploratory softmax residuals from v103.explore. After lower price replacement, high priced offers in the new range had stronger gain than expected. For stable prices and an unchanged query the mass of actions on repeats was overestimated. Earlier dates and many related rules have already been studied.',
      'exposure':'Pair each displayed search with the latest coherent earlier one that shares at least two candidate IDs. Require 2 to 1800 seconds, one date, matching location and counts of buyer, category and item views on both links. All shared items must have strictly increased in age with lags agreeing to within 20s. At least two incoming and two outgoing offers. Shared context cannot verify identity.',
      'shift':'Average sign of price differences between incoming and outgoing, and incoming and shared. Tilt toward upper end of the current range, mildly for stable assortments and more strongly for a price drop. Damp on small changes of membership and previously opened items.',
      'paging':'For the identical query with little price shift, penalize previously exposed offers without recorded views most strongly at high within-page pCTR. Unrelated subsequent contexts may produce the same observed change.',
      'features_sha256':hashlib.sha256((ROOT/'v103/transition.py').read_bytes()).hexdigest(),
      'decision':'Positive D0-2, D3 with at least three of five wins, D4, late and all with both uniform and clipped shift weights vs V81. Additional thinning check required before any release.'}
def scores(b,a):
    fields=infer(b,a)
    k=fields['support'];q=fields['period']
    selective=np.sqrt((k/(1+k))*(q/(q+3.)))
    seen=np.where(a[:,8]>0,.25,1.)
    shift=fields['pshift']
    cross=fields['pcross']
    # A downward shift suggests a preference for the upper end of the narrower assortment.
    weight=np.interp(shift,[-.55,-.12,.12,.55],[.27,.085,.065,.0])
    price=selective*seen*fields['ppos']*(weight+.09*np.maximum(0.,-cross))
    # Displayed pages with largely stable prices and query text can include repeatedly surfaced ads.
    stable=fields['query']*np.interp(abs(shift),[0,.15,.45],[1.,1.,0.])
    rank=a[:,16].astype(float)
    repeat=selective*stable*(1-fields['enter'])*(a[:,8]==0)*(-.09-.21*rank)
    return dict(progression=price+repeat,range=price,paging=repeat)
def coverage(b,d):
    return {k:dict(active_items=int((v!=0).sum()),active_searches=int((np.maximum.reduceat(v,b.starts)!=np.minimum.reduceat(v,b.starts)).sum()),
                   prior_searches=int(len(b.starts)),mean_abs=float(np.mean(abs(v)))) for k,v in d.items()}
def variants(b,a,base,v):
    z,_=baseline(b,a,base,v)
    w=z+changes(b.d.group,a)[0]['two_days']
    delta=scores(b,a)
    write(OUT/f'coverage_{b.d.name}.json',coverage(b,delta))
    return dict(v67=z,v81=w,**{k:w+x for k,x in delta.items()})
def test_coverage():
    days=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    group=np.load(ROOT/'cache/g_test.npy',mmap_mode='r')
    features=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    summary={}
    for day in np.unique(days):
        i=np.flatnonzero(days==day)
        g=group[i]
        starts=group_starts(g)
        b=SimpleNamespace(d=SimpleNamespace(name='test',rows=i,group=g),starts=starts,sizes=np.diff(np.r_[starts,len(i)]))
        summary[str(day)]=coverage(b,scores(b,features[i]))
    write(OUT/'coverage_test.json',summary)
if __name__=='__main__':
    evaluate('v103/progression.py',SPEC,variants,OUT,NAMES)
    test_coverage()
