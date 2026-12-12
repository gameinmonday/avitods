"""Transfer the frozen recent rules to fresh V3-only rankings under a calendar embargo.

This is not an end-to-end replay of the V209 stack. Dates and rules have been explored.
Different training cutoffs evaluated on the same day share the exact same labels.
"""
from v213.embargo import CACHE,OUT,ROOT,write,digest,FOLDS
from v213.proxy import get
from v186.context import original,dataset,PreparedNDCG,ci,WORDS
from v183.duplicate import shifts
from v201.sequence import continuous,signals,codes
from v196.scarcity import changes
from v209.combine import apply
from v200.evaluate import compare,observe
import numpy as np,pandas as pd,json,sys
from pathlib import Path
REPORT=OUT.parent/'checks'
LABELS=['v3','duplicate','sequence','catalog','budget','joint']
TESTS=[('joint','v3'),('joint','sequence'),('joint','catalog'),('joint','budget'),('catalog','sequence'),('budget','sequence'),('sequence','duplicate'),('duplicate','v3')]
def baseline(h,d):
    if (h,d)==(1,4):
        path=Path(sys.argv[1] if len(sys.argv)>1 else '/tmp/gap98')/'v3/final_test.npy'
        assert digest(path)==json.loads((ROOT/'results_v98/gap/base.json').read_text())['base_sha256']
    else:
        key=f'd{h}_to_{d}'
        path=CACHE/f'{key}.npy'
        assert digest(path)==json.loads((OUT/f'{key}.json').read_text())['sha256']
    return np.load(path).astype(float)
def scores(b,a,h,d):
    p=baseline(h,d)
    assert len(p)==len(a)
    w=np.load(WORDS/'signatures_train.npy',mmap_mode='r')[b.d.rows,0]
    duplicate=p+shifts(b,a,w)['expensive']
    sequence=continuous(b,duplicate,signals(b,a,codes()[b.d.rows]))
    more=apply(b,sequence,get(h,d),changes(b,a)['combined'])
    return dict(v3=p,duplicate=duplicate,sequence=sequence,**{k:more[k] for k in ('catalog','budget','joint')})
def fold(h,d):
    b,a,_=dataset(d)
    frozen=scores(b,a,h,d)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    values={k:observe(b,m,ok,v) for k,v in frozen.items()}
    for k in LABELS:
        np.testing.assert_allclose(values[k][:,0],m.per_query(frozen[k])[ok],atol=2.e-15,rtol=0.)
    for k in ['joint','catalog','budget']:
        np.testing.assert_array_equal(values[k][:,2:],values['sequence'][:,2:])
    if (h,d)==(1,4):assert abs(m.mean(frozen['v3'])-.305061)<.000001
    meta=original().set_index('query_index').loc[m.group_ids[ok]]
    return values,meta

def measure():
    obs={}
    summaries=[];tests=[]
    def record(data,frame,train,d,skip):
        g=pd.MultiIndex.from_frame(frame[['day','component']])
        w=frame.pooled_odds.clip(.2,5.).to_numpy()
        info=dict(fit=train,day=d,skipped=skip)
        summaries.append(dict(**info,n=len(frame),**{k:x[:,0].mean() for k,x in data.items()}))
        for k,r in TESTS:
            tests.append(dict(**info,ref=r,**compare(k,data[r],data[k],g,w)))
    for h,d in [*FOLDS,(1,4)]:
        data,meta=fold(h,d)
        record(data,meta,h,d,d-h)
        obs[h,d]=data,meta
    # Summaries combine distinct held-out dates, never two predictions for one day.
    for gap in (1,2):
        chunk=[v for (h,d),v in obs.items() if d-h==gap]
        all_values={k:np.concatenate([x[0][k] for x in chunk]) for k in LABELS}
        record(all_values,pd.concat([x[1] for x in chunk]),'rolling','pooled',gap)
    REPORT.mkdir(exist_ok=True,parents=True)
    t=pd.DataFrame(summaries)
    t.to_csv(REPORT/'summary.csv',index=False)
    pd.DataFrame(tests).rename(columns={'v183':'baseline'}).to_csv(REPORT/'paired.csv',index=False)
    print(t.round(6).to_string(index=False),flush=True)
if __name__=='__main__':measure()
