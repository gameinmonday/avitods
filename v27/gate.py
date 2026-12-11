"""Use the pairwise reranker only where the historical domain is at least as likely as test."""
import json
import numpy as np
import pandas as pd
from v19.bench import ROOT,report,write,details,digest
OUT=ROOT/'results_v27/gate'
SPEC={'primary':'domain','decision':'D2 alone: split at equal prior domain odds. Use V24 if pooled V11 OOF test/train odds are below one, V25 otherwise.',
      'control':'Repeat the same switch with V26 full (V25 + V24 correction) in the training-like region.',
      'history':'Chronological predictions from V24-V26, D0 and D1 retain V22. No score blending within lists.',
      'acceptance':'Check D3 and D4, paired V25 deltas, V11 primary shift, fraction of test with odds below 1. Exploratory due to prior evaluation and shared dates.'}
def evaluate():
    write(OUT/'choice.json',{**SPEC,'sha256':digest(ROOT/'v27/gate.py')})
    key=['day','query_index']
    def read(rel,cols=None):return pd.read_csv(ROOT/rel/'per_query.csv.gz',usecols=cols,float_precision='round_trip')
    x=read('results_v25/micro').rename(columns={'micro':'v25'})
    x=x.merge(read('results_v24/transport',key+['tilted']),on=key,validate='one_to_one').merge(read('results_v26/combo',key+['full']),on=key,validate='one_to_one')
    a=x.pooled_odds<1
    x['domain']=np.where(a,x.tilted,x.v25)
    x['joint']=np.where(a,x.full,x.v25)
    report(x,['domain','joint'],OUT)
    out={}
    for name in ['domain','joint']:
        stats=details(x.drop(columns='v15').rename(columns={'v25':'v15',name:'candidate'}))
        print(name,'vs V25',[(d,round(1e6*f['vs_v15']['mean'])) for d,f in stats['days'].items()],stats['fold_wins'],stats['all']['vs_v15'],stats['late']['weighted_vs_v15'])
        out[name]=json.loads(json.dumps(stats).replace('v15','v25'))
    write(OUT/'against_v25.json',out)
if __name__=='__main__':evaluate()
