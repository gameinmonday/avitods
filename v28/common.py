"""Reconstruct production V27 or historical per-day scores and validate against locked query metrics."""
from v19.bench import ROOT,array,write,report,frame,reference,details,digest
from v23.contrast import make,Boundary
from v24.transport import pred,BASE
from v19.offer import components
from v27.domain import OUT as DOMAIN
import numpy as np
import pandas as pd
import json

def restore(b):
    part=b.d.name
    v,x,names=make(b)
    if part in ['0','1']:
        v24=v25=v
    else:
        if part=='test':
            from v24.export import model
            coef=model()
            path='pred_test.npy'
        else:
            coef=json.loads((ROOT/f'results_v24/transport/day{part}.json').read_text())['tilted']
            path=f'pred_day{part}.npy'
        assert list(coef)==['gap',*names]
        v24=pred(v,x,np.asarray(list(coef.values())))
        neural=np.load(ROOT/'results_v22/neural'/path,mmap_mode='r')
        parts=components(array(b),array(b,'offer_shape','v2/cache'))
        v25=neural+parts['bulk']+parts['revisit']
    if part=='test':
        from v27.export import odds
        ratio=odds()[b.d.group]
    else:ratio=np.load(DOMAIN/'train.npy')[b.d.group]
    v27=np.where(ratio<1,v24,v25)
    if part=='test' and (ROOT/'results_v27/gate/domain/scores.npy').is_file():
        np.testing.assert_array_equal(v27,np.load(ROOT/'results_v27/gate/domain/scores.npy'))
    return v27,v24,v25,ratio,x,names

def compare28(f,names,out):
    old=pd.read_csv(ROOT/'results_v27/gate/per_query.csv.gz',usecols=['query_index','domain'],float_precision='round_trip').set_index('query_index')
    np.testing.assert_allclose(f.v27,old.loc[f.query_index,'domain'],atol=2e-15,rtol=0.)
    report(f,names,out)
    against={}
    for k in names:
        s=details(f.drop(columns='v15').rename(columns={'v27':'v15',k:'candidate'}))
        against[k]=json.loads(json.dumps(s).replace('v15','v27'))
        print(k,'vs V27', [round(row['vs_v15']['mean']*1e6,1) for row in s['days'].values()],s['fold_wins'],*[round(s[h][j]['mean']*1e6,1) for h in ('all','late') for j in ('vs_v15','weighted_vs_v15')],flush=True)
    write(out/'against_v27.json',against)
