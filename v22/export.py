"""One-command test-only V22 submission from cached stack components."""
from v20.export import export,OPTIONS,verify_formula
from v22.auction import variants
from v19.bench import ROOT
from v2.offer_shape import features
import json,numpy as np

def prepare():
    for version,formula in (('v19','offer'),('v20','recent'),('v21','fatigue'),('v22','auction')):
        verify_formula(version,formula)
    target=ROOT/'v2/cache/offer_shape_test.npy'
    target.parent.mkdir(exist_ok=True,parents=True)
    names=json.loads((ROOT/'cache/names.json').read_text())
    x=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    g=np.load(ROOT/'cache/g_test.npy',mmap_mode='r')
    shape=features(x,g,names)
    if target.exists():
        np.testing.assert_array_equal(shape,np.load(target,mmap_mode='r'))
    else:
        np.save(target,shape)
    OPTIONS['supply']=(variants,'v22','auction','supply')
if __name__=='__main__':
    prepare()
    export(['supply'])
