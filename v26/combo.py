"""Combine frozen V24 and V25 corrections, with an equal mixture as a lower-variance alternative."""
import json
import numpy as np
import pandas as pd
from v24.transport import make,pred
from v19.bench import ROOT,array,run
from v25.check import run as compare
from v19.offer import components
OUT=ROOT/'results_v26/combo'
SPEC=dict(anchor='V22',primary='full',control='half',
    formula='V25 + V24 correction with fixed multiplier 1 or 0.5. No joint retraining, all V24 and V25 weights frozen. Days 0 and 1 keep V22.',
    gate='Report D2-4, D3 folds vs V22, weighted all and late. Treat as experimental unless D4 and shifted D3-4 both improve over V25.')
def candidates(b,base):
    name=b.d.name
    v,x,cols=make(b)
    filename='pred_test.npy' if name=='test' else f'pred_day{name}.npy'
    neural=np.load(ROOT/'results_v22/neural'/filename,mmap_mode='r')
    p=components(array(b),array(b,'offer_shape','v2/cache'))
    early=name in ['0','1']
    v25=neural+p['bulk']+p['revisit']
    if early:
        np.testing.assert_array_equal(v25,v)
        return dict(v22=v,full=v,half=v)
    if name=='test':
        from v24.export import model
        pars=model()
    else:
        pars=json.loads((ROOT/f'results_v24/transport/day{name}.json').read_text())['tilted']
    assert list(pars)==['gap',*cols]
    change=pred(v,x,np.asarray(list(pars.values())))-v
    return dict(v22=v,full=v25+change,half=v25+.5*change)
if __name__=='__main__':
    run(__file__,OUT,SPEC,candidates)
    compare(OUT,['full','half'])
