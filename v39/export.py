"""Export the retained-modifier-only ablation from a frozen V30, ignoring the same-query multiplier."""
import numpy as np
import pandas as pd
import json
from v28.common import ROOT,write,array,digest
from v20.export import export,OPTIONS,verify_formula,KEYS,TYPES,PackingReference,diff
from v30.export import restore as restore30,score as score30
from v39.rewrite import variants,OUT
def score(b,base):
    old=score30(b,base)['fresh']
    prior=ROOT/'results_v30/fresh/fresh/scores.npy'
    if prior.is_file():np.testing.assert_array_equal(old,np.load(prior))
    delta=variants(b,array(b),base)['retain']
    new=old+delta
    keys=pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS]
    ref=PackingReference(keys)
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')[b.d.rows]
    moved=np.logical_or.reduceat(delta>0,b.starts)
    write(OUT/'vs_v30.json',dict(scores=int((delta>0).sum()),queries=int(moved.sum()),
        by_day={str(d):int((moved&(day[b.starts]==d)).sum()) for d in np.unique(day)},
        **diff(ref,ref.indices(old),ref.indices(new))))
    return {'retain':new}
def restore():
    restore30()
    recipe=ROOT/'results_v31/intent/design.json'
    if not recipe.exists():recipe=ROOT/'v31/reference/intent/design.json'
    assert digest(ROOT/'v31/intent.py')==json.loads(recipe.read_text())['source_sha256']
    verify_formula('v39','rewrite')
    OPTIONS['retain']=(score,'v39','rewrite','retain')
if __name__=='__main__':
    restore()
    export(['retain'])
