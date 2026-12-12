"""Price-independent exposure fatigue: two earlier slates, separated and persistent repeats."""
import json,resource
from types import SimpleNamespace
from v114.ablate import decompose,ROOT,np,run,write,pd,ci
from v111.contacts import against
from v112.verify import actions
from v118.trajectory import OUT,history
from v19.bench import digest
from evaluate import group_starts
NAMES=['chain','intermittent','consecutive']
SPEC=dict(primary=NAMES[0],controls=NAMES[1:],anchor='V109 veto',
  development='D0-2 only. Among top-16 V109 candidates with no recorded item views and a trusted two-hop history, empirical normalized gains on a repeat from either previous slate were 76.32 vs 110.24 expected for overlap <=20%, 150.63 vs 151.16 above 95%. Marginal deficit concentrated on high pCTR ranks. Both resurfacing and continuous listings showed less than predicted on every development date.',
  links='Within-date increasing age only. A supported pointer matches the same item, location and counts of prior 7d views (all, in category, of this item). At least two pointers, lags 2..1800 s, lag spread <=20 s. Choose the closest corroborated prior display B, then the predecessor A of B by the same rule. No inference of actual buyer identity.',
  trajectory_sha=digest(ROOT/'v118/trajectory.py'),
  rule='Only unseen candidates with previous pointer to A or B. Discount of 0.32 at up to 20% B-to-C support, linear taper to zero by 50% support. Multiply by current pCTR salience, 0.3 through median rising linearly to 1 at percentile .85. Intermittent labels a match to A absent from B and temporally compatible with both edges. Consecutive means a current match to B, irrespective of presence in A. Controls are disjoint.',
  gate='Positive pooled D0–2, D3 with at least three of five parts, D4, late, all, weighted late and weighted all vs V109. Stress and gap checks before any release. Reused historical validation.')
def corrections(a,t):
    overlap=np.interp(t['share'],[.2,.50],[1.,0.])
    salience=np.interp(a[:,16],[.5,.85],[.30,1.])
    magnitude=-.32*overlap*salience*(a[:,8]==0)
    off=magnitude*(t['state']==5)
    on=magnitude*np.isin(t['state'],[4,6,7])
    assert np.isfinite(off+on).all()
    return dict(chain=off+on,intermittent=off,consecutive=on)
def measure(b,a,day):
    info=history(b,a)
    delta=corrections(a,info)
    report=dict(queries=int(len(b.starts)),rows=len(a),states=np.bincount(info['state'],minlength=10).tolist())
    for k,x in delta.items():
        changed=np.maximum.reduceat(x,b.starts)!=np.minimum.reduceat(x,b.starts)
        report[k]=dict(rows=int(np.count_nonzero(x)),queries=int(changed.sum()))
    write(OUT/f'coverage_{day}.json',report)
    return delta
class Trial:
    def __init__(self):self.parts=[]
    def __call__(self,b,a,base,v):
        anchors,parts=decompose(b,a,base,v)
        w=anchors['v109']
        variants={k:w+x for k,x in measure(b,a,b.d.name).items()}
        self.parts.extend(actions(b,dict(v109=w,**variants)))
        return anchors|variants
def coverage():
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    g=np.load(ROOT/'cache/g_test.npy',mmap_mode='r')
    a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    for d in np.unique(day):
        ix=np.flatnonzero(day==d)
        s=group_starts(g[ix])
        b=SimpleNamespace(d=SimpleNamespace(name='test',rows=ix,group=g[ix]),starts=s,sizes=np.diff(np.r_[s,len(ix)]))
        measure(b,a[ix],f'test{d}')
def report():
    details=json.loads((OUT/'against_v109.json').read_text())
    pooled=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    groups=pd.read_csv(ROOT/'results_v21/audit/clusters.csv.gz',usecols=['query_index','component','day'])
    df=pooled.merge(groups,how='left',on=['day','query_index'],validate='1:1')
    assert len(df)==31292 and df.component.notna().all()
    result={}
    for k in NAMES:
        z=details[k]
        raw_checks=[z['days'][str(d)]['vs_v109']['mean'] for d in (3,4)]+[z[t]['vs_v109']['mean'] for t in ('early','late','all')]
        weighted=[z[t]['weighted_vs_v109']['mean'] for t in ('late','all')]
        passed=min(raw_checks+weighted)>0 and z['fold_wins']>=3
        r=dict(passed=passed,fold_wins=z['fold_wins'],ndcg=z['all']['candidate'])
        for period,x in [('all',df),('late',df[df.day>=3])]:
            clusters=pd.MultiIndex.from_frame(x[['day','component']])
            r[period]=ci((x[k]-x.v109).to_numpy(),np.ones(len(x)),clusters)
        result[k]=r
        print(k,r,flush=True)
    write(OUT/'decision.json',result)
if __name__=='__main__':
    fn=Trial()
    run('v118/chain.py',SPEC,fn,OUT,NAMES)
    against(OUT,NAMES)
    pd.DataFrame(fn.parts).to_csv(OUT/'actions.csv',index=False)
    report()
    coverage()
    print('peak MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,flush=True)
