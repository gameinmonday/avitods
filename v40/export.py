"""Export the V40 implicit query expansion and compare every test top ten against V39."""
import numpy as np
import pandas as pd
from v28.common import ROOT,write,array
from v20.export import export,OPTIONS,verify_formula,KEYS,TYPES,PackingReference,diff
from v39.export import restore as restore39,score as score39
from v40.implicit import variants,OUT

def score(b,base):
    old=score39(b,base)['retain']
    prior=ROOT/'results_v39/rewrite/retain/scores.npy'
    if prior.is_file():np.testing.assert_array_equal(old,np.load(prior))
    a=array(b)
    delta=variants(b,a,base)['implicit']
    assert np.all(delta>=0) and np.all(a[delta>0,8]==0)
    new=old+delta
    keys=pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS]
    ref=PackingReference(keys)
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')[b.d.rows]
    moved=np.logical_or.reduceat(delta>0,b.starts)
    write(OUT/'vs_v39.json',dict(scores=int((delta>0).sum()),queries=int(moved.sum()),
        by_day={str(d):int((moved&(day[b.starts]==d)).sum()) for d in np.unique(day)},
        **diff(ref,ref.indices(old),ref.indices(new))))
    return {'implicit':new}
def restore():
    restore39()
    verify_formula('v40','implicit')
    OPTIONS['implicit']=(score,'v40','implicit','implicit')
if __name__=='__main__':
    restore()
    export(['implicit'])
