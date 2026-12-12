"""One row per fixed choice. Deltas below are in 1e-6 NDCG."""
from pathlib import Path
import pandas as pd
import numpy as np
def summarize(out):
    t=pd.read_csv(out/'vs_v225.csv',float_precision='round_trip')
    b=pd.read_csv(out/'gap.csv',float_precision='round_trip').set_index('model')
    a=pd.read_csv(out/'actions_vs_v225.csv',float_precision='round_trip')
    cols=['0','1','2','3','4','all','early','late','contacts']
    m=t.pivot(index='model',columns='period',values='delta')[cols]*1.e6
    m['folds']=t[t.period.str.startswith('d3_')].assign(positive=t.delta>0).groupby('model').positive.sum()
    for period in ['all','late']:
        g=t[t.period==period].set_index('model')
        m[f'ndcg_{period}']=g.candidate
        m[f'weighted_{period}']=g.weighted_delta*1.e6
        m[f'low_{period}']=g.low95*1.e6
        m[f'high_{period}']=g.high95*1.e6
        selected=a if period=='all' else a[a.day>=3]
        rows=selected.groupby('name')[['weighted_opens','weighted_contacts','contact_slots','n']].sum()
        m[f'contact_{period}']=1.e6*rows.weighted_contacts/rows.n
        m[f'contact_slots_{period}']=rows.contact_slots
        np.testing.assert_allclose(m[period],1.e6*(rows.weighted_opens+rows.weighted_contacts)/rows.n,atol=2.e-8,rtol=0.)
    m['gap']=b.delta*1.e6;m['gap_contact']=b.contact_delta*1.e6
    m.to_csv(out/'summary.csv')
    print(m[[*cols[:-1],'folds','weighted_all','contact_all','contact_late','gap','gap_contact']].round(2).to_string())
    return m
if __name__=='__main__':
    import sys
    summarize(Path(sys.argv[1]))
