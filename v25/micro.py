"""Combine the temporal 129-parameter multiplier with batch and revisit effects from V22."""
from v19.bench import ROOT,array,run
from v22.auction import components,variants
import numpy as np
SPEC=dict(primary='micro',base='V22 supply',
          model='Precomputed V22 repeat-strength MLP, trained using only days before yesterday. Frozen OOF arrays. D0 and D1 equal V22.',
          check='Compare to V22 on learned days 2-4, D3 folds, D4, V11 weighted all and late. No coefficient selection.')
def candidate(b,base):
    name=b.d.name
    path='pred_test.npy' if name=='test' else f'pred_day{name}.npy'
    neural=np.load(ROOT/'results_v22/neural'/path,mmap_mode='r')
    shape=array(b,'offer_shape','v2/cache')
    a=array(b)
    c=components(a,shape)
    ref=variants(b,base)
    v22=ref['supply']
    micro=neural+c['bulk']+c['revisit']
    if name in ('0','1'):np.testing.assert_array_equal(micro,v22)
    return dict(v22=v22,micro=micro)
if __name__=='__main__':run(__file__,ROOT/'results_v25/micro',SPEC,candidate)
