"""Apply the fixed domain decision and audit the chosen ranking of every search."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
from v19.bench import ROOT,digest,write
from v20.export import OPTIONS,export,KEYS,TYPES,PackingReference
from v15.metric_submit import diff
from v24.export import restore as restore24
from v25.export import restore as restore25
from v27.domain import FEATURES,OUT as DOMAIN,StratifiedKFold,query_table,lgb
OUT=ROOT/'results_v27/gate'
ARCHIVE=ROOT/'v27/reference'

def odds():
    modeldir=DOMAIN if (DOMAIN/'classifier_0.txt').is_file() else ARCHIVE/'domain'
    report=json.loads((modeldir/'report.json').read_text())
    nt,nv=report['train'],report['test']
    domain=np.r_[np.zeros(nt,np.uint8),np.ones(nv,np.uint8)]
    table=query_table('test')
    assert len(table)==nv
    prob=np.full(nv,np.nan)
    for f,(_,val) in enumerate(StratifiedKFold(5,shuffle=True,random_state=report['seed']).split(domain,domain)):
        path=modeldir/f'classifier_{f}.txt'
        assert digest(path)==report['classifier_sha256'][f]
        model=lgb.Booster(model_file=str(path))
        ix=val[val>=nt]-nt
        prob[ix]=model.predict(table.iloc[ix][FEATURES],num_threads=1)
    assert np.isfinite(prob).all()
    ratio=prob/(1-prob)
    assert int((ratio<1).sum())==report['odds_below_1_test']
    if (DOMAIN/'test.npy').is_file():
        np.testing.assert_allclose(ratio,np.load(DOMAIN/'test.npy'),rtol=0,atol=1e-14)
    return ratio

def selected(b,base):
    route=odds()<1
    v24=OPTIONS['tilted'][0](b,base)['tilted']
    v25=OPTIONS['micro'][0](b,base)['micro']
    for dest,value in [('results_v24/transport/tilted',v24),('results_v25/micro/micro',v25)]:
        saved=ROOT/dest/'scores.npy'
        if saved.is_file():np.testing.assert_array_equal(value,np.load(saved))
    result=np.where(np.repeat(route,b.sizes),v24,v25)
    assert len(result)==979632
    ids=pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS]
    ref=PackingReference(ids)
    top=ref.indices(result)
    a,c=ref.indices(v24),ref.indices(v25)
    np.testing.assert_array_equal(top,np.where(np.repeat(route,np.minimum(ref.sizes,10)),a,c))
    write(OUT/'routing.json',dict(selected24=int(route.sum()),selected25=int((~route).sum()),queries=len(route),
        verified_positions=len(top),vs_v25=diff(ref,c,top),vs_v24=diff(ref,a,top)))
    return {'domain':result}

def restore():
    restore24()
    restore25()
    recipe=OUT/'choice.json'
    if not recipe.is_file():recipe=ARCHIVE/'gate/choice.json'
    assert digest(ROOT/'v27/gate.py')==json.loads(recipe.read_text())['sha256']
    OPTIONS['domain']=(selected,'v27','gate','domain')
if __name__=='__main__':
    restore()
    export(['domain'])
