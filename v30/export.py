"""Export frozen V30, checking the complete V27 score vector when available."""
import numpy as np
import pandas as pd
from v28.common import ROOT,write,array
from v20.export import export,OPTIONS,verify_formula,KEYS,TYPES,PackingReference,diff
from v27.export import restore as restore27,selected
from v30.fresh import signals,OUT

def score(b,base):
    old=selected(b,base)['domain']
    prior=ROOT/'results_v27/gate/domain/scores.npy'
    if prior.is_file():np.testing.assert_array_equal(old,np.load(prior))
    delta=signals(array(b))['fresh']
    new=old+delta
    keys=pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS]
    ref=PackingReference(keys)
    write(OUT/'vs_v27.json',dict(scores=int((delta>0).sum()),queries=int(np.logical_or.reduceat(delta>0,b.starts).sum()),
                                 **diff(ref,ref.indices(old),ref.indices(new))))
    return {'fresh':new}
def restore():
    restore27()
    verify_formula('v30','fresh')
    OPTIONS['fresh']=(score,'v30','fresh','fresh')
if __name__=='__main__':
    restore()
    export(['fresh'])
