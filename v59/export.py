"""Export the affordability-weighted version using only pre-test inventory evidence."""
import json
import numpy as np
import pandas as pd
from v28.common import ROOT,write,array,digest
from v20.export import export,OPTIONS,verify_formula,KEYS,TYPES,PackingReference,diff
from v45.export import restore as restore45,score as score45
from v59.rediscovery import signal,OUT
def score(b,base):
    old=score45(b,base)['catalog']
    ref45=ROOT/'results_v45/catalog/catalog/scores.npy'
    if ref45.exists():np.testing.assert_array_equal(old,np.load(ref45))
    a=array(b)
    delta=signal(b,a)['affordable']
    assert np.isfinite(delta).all() and (delta>=0).all() and (delta[a[:,8]>0]==0).all()
    new=old+delta
    keys=pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS]
    ref=PackingReference(keys)
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')[b.d.rows]
    moved=np.logical_or.reduceat(delta!=0,b.starts)
    write(OUT/'vs_v45.json',dict(scores=int((new!=old).sum()),queries=int(moved.sum()),
        by_day={str(d):int((moved&(day[b.starts]==d)).sum()) for d in np.unique(day)},
        history='only training item_id and locations from earlier days plus current user_item_views_7d and within-query price percentile',
        **diff(ref,ref.indices(old),ref.indices(new))))
    return {'affordable':new}
def restore():
    restore45()
    verify_formula('v58','reach')
    verify_formula('v59','rediscovery')
    OPTIONS['affordable']=(score,'v59','rediscovery','affordable')
def describe():
    p=OUT/'affordable/export.json'
    values=json.loads(p.read_text())
    values['source']='V45 plus observed item_id in historical inventory. No action labels in the new layer.'
    write(p,values)
if __name__=='__main__':
    restore()
    export(['affordable'])
    describe()
