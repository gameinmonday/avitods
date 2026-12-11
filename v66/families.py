"""Compare individual models and model families using exactly the same time splits as the frozen ensemble."""
from v61.age import experiment,ROOT,write,np,against59
from v59.rediscovery import signal
from v8.data import COMPONENTS
from v9.fusion import tiny_scores
from evaluate import standardize_by_query
OUT=ROOT/'results_v66/families'
NAMES=['pctr',*COMPONENTS,'tiny_v6','boosting','neural','balanced','v2_mix','published59']
SPEC={'primary':'balanced','weights':'Use V2 out-of-sample weights restricted to three tree models, or to three neural predictors, renormalized to sum to one in each group. The balanced variant averages in-query z scores of those two pools. Sparse linear, V6 and hard16 are shown individually. V2 is its original frozen ensemble. V59 includes all subsequent stages.',
      'components':NAMES,'reports':'Do not interpret individual V3 components as their exact marginal contribution. No new fitted parameters. Compare each historical split using identical candidate ordering and linear normalized gain. Hard16 is a reranking stage that itself uses predictions upstream.'}
def variants(b,a,base,v):
    d=b.d
    prediction={'pctr':a[:,0]}
    prediction.update({k:d.raw[:,j] for j,k in enumerate(COMPONENTS)})
    prediction['tiny_v6']=tiny_scores(d)
    w=d.v2_weights[d.config]
    def restricted(cols):
        selected=w[:,cols]
        assert (selected.sum(1)>0).all()
        return (d.z[:,cols]*selected).sum(1)/selected.sum(1)
    prediction['boosting']=restricted([0,5,6])
    prediction['neural']=restricted([1,2,3])
    prediction['balanced']=.5*(standardize_by_query(d.group,prediction['boosting'])+standardize_by_query(d.group,prediction['neural']))
    prediction['v2_mix']=d.baseline
    prediction['published59']=v+signal(b,a)['affordable']
    assert list(prediction)==NAMES
    return prediction
if __name__=='__main__':
    experiment('v66/families.py',SPEC,variants,OUT)
    against59(OUT,NAMES)
    import pandas as pd
    f=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    report={}
    for name in NAMES+['v3','blend99','v15','v40']:
        report[name]={str(d):float(g[name].mean()) for d,g in f.groupby('day')}
        report[name].update(overall=float(f[name].mean()),late=float(f.loc[f.day>=3,name].mean()))
    write(OUT/'summary.json',report)
