"""Apply the fixed V45 catalogue adjustment on top of frozen V40 scores."""
import numpy as np
import pandas as pd
import json
from v28.common import ROOT,write,array,digest
from v20.export import export,OPTIONS,verify_formula,KEYS,TYPES,PackingReference,diff
from v40.export import restore as restore40,score as score40
from v45.catalog import variants,OUT

def score(b,base):
    old=score40(b,base)['implicit']
    prior=ROOT/'results_v40/implicit/implicit/scores.npy'
    if prior.is_file():np.testing.assert_array_equal(old,np.load(prior))
    delta=variants(b,array(b),base)['catalog']
    assert np.all(delta<=0)
    new=old+delta
    keys=pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS]
    ref=PackingReference(keys)
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')[b.d.rows]
    moved=np.logical_or.reduceat(delta!=0,b.starts)
    write(OUT/'vs_v40.json',dict(scores=int((delta!=0).sum()),queries=int(moved.sum()),
        by_day={str(d):int((moved&(day[b.starts]==d)).sum()) for d in np.unique(day)},
        history='only earlier training title, item_id, day, category and price features, no actions required',
        **diff(ref,ref.indices(old),ref.indices(new))))
    return {'catalog':new}
def restore():
    restore40()
    p=ROOT/'results_v41/title/choice.json'
    if not p.exists():p=ROOT/'v41/reference/title/choice.json'
    assert digest(ROOT/'v41/template.py')==json.loads(p.read_text())['sha256']
    verify_formula('v45','catalog')
    OPTIONS['catalog']=(score,'v45','catalog','catalog')
def describe():
    p=OUT/'catalog/export.json'
    values=json.loads(p.read_text())
    values['source']='frozen V40 test scores plus label-free historical inventory features from earlier train dates'
    write(p,values)
if __name__=='__main__':
    restore()
    export(['catalog'])
    describe()
