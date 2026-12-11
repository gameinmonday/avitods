"""Report paired query changes relative to V21 and the fixed V11 shift audit."""
from v19.bench import ROOT,write,details
import numpy as np
import pandas as pd

def compare(folder,candidates):
    ref=pd.read_csv(ROOT/'results_v21/fatigue/per_query.csv.gz',float_precision='round_trip')
    key=['day','query_index']
    cand=pd.read_csv(folder/'per_query.csv.gz',float_precision='round_trip')
    frm=ref.merge(cand[key+candidates],on=key,validate='one_to_one')
    assert len(frm)==31292
    out={}
    for col in candidates:
        df=frm[['day','query_index','fold','n_contacts','blend99','pooled_odds','selective',col]]
        rep=details(df.rename(columns={'selective':'v15',col:'candidate'}))
        print(col,'all',round(rep['all']['candidate'],7),'Δ to v21 in millionths',
              [round(s['vs_v15']['mean']*1e6) for s in rep['days'].values()],
              'folds',rep['fold_wins'],'all,weighted,late,late weighted',
              *[round(rep[k][c]['mean']*1e6) for k in ('all','late') for c in ('vs_v15','weighted_vs_v15')])
        def move(d):
            if not isinstance(d,dict):return d
            return {k.replace('v15','v21'):move(v) for k,v in d.items()}
        out[col]=move(rep)
    write(folder/'against_v21.json',out)
if __name__=='__main__':
    import sys
    compare(ROOT/sys.argv[1],sys.argv[2:])
