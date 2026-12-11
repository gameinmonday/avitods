"""Paired, covariance-shift and cluster evaluation vs the fixed V22 release."""
import numpy as np,pandas as pd,sys,json
from v19.bench import ROOT,details,write
from pathlib import Path
def run(path,names):
    x=pd.read_csv(path/'per_query.csv.gz',float_precision='round_trip')
    ref=pd.read_csv(ROOT/'results_v22/auction/per_query.csv.gz',float_precision='round_trip',usecols=['day','query_index','supply'])
    x=x.merge(ref,on=['day','query_index'],validate='one_to_one')
    if 'v22' in x: np.testing.assert_allclose(x.v22,x.supply,rtol=0,atol=2e-15)
    x=x.drop(columns=['v15']).rename(columns={'supply':'v15'})
    out={}
    for col in names:
        stats=details(x.rename(columns={col:'candidate'}))
        print(col,[round(s['vs_v15']['mean']*1e6,1) for s in stats['days'].values()],stats['fold_wins'],*[round(stats[k][a]['mean']*1e6,1) for k in ('all','late') for a in ('vs_v15','weighted_vs_v15')])
        out[col]=json.loads(json.dumps(stats).replace('v15','v22'))
    write(path/'deltas_to_v22.json',out)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2:])
