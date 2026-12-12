"""Paired comparisons with V238 posterior and the neural ablation."""
from pathlib import Path
import numpy as np
import pandas as pd
from v233.base import original,ci,ROOT
OUT=ROOT/'results_v239/transfer'
PRIOR=ROOT/'results_v238/slate'

def read(folder,gap):
    return pd.read_csv(folder/('gap_query.csv.gz' if gap else 'per_query.csv.gz'),float_precision='round_trip').set_index('query_index')
def run():
    rows=[]
    groups=original().set_index('query_index')
    for gap in [False,True]:
        t=read(OUT,gap);r=read(PRIOR,gap).loc[t.index]
        t['posterior']=r.posterior
        t['component']=groups.loc[t.index,'component']
        t['weight']=groups.loc[t.index,'pooled_odds'].clip(.2,5.)
        periods=[('gap',t)] if gap else [('all',t),('early',t[t.day<3]),('late',t[t.day>=3]),*t.groupby('day')]
        for tag,u in periods:
            g=u.component if gap else pd.MultiIndex.from_frame(u[['day','component']])
            for model,ref in [('joint','posterior'),('control','posterior'),('affirm','posterior'),('joint','control')]:
                d=(u[model]-u[ref]).to_numpy()
                m=ci(d,np.ones(len(d)),g)
                rows.append(dict(period=str(tag),model=model,reference=ref,n=len(d),delta=m['mean'],
                    weighted=np.average(d,weights=u.weight),low95=m['ci95'][0],high95=m['ci95'][1],
                    wins=int((d>1.e-14).sum()),losses=int((d< -1.e-14).sum())))
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'paired_controls.csv',index=False)
    print(t.pivot(index=['model','reference'],columns='period',values='delta').mul(1.e6).round(2).to_string())
if __name__=='__main__':run()
