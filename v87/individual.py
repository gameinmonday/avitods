"""Standalone V85/V86 matching, same OOF keys and exact V6 reference."""
from v15.metric_boundary import Boundary
from v85.verify import forecasts as norm
from v86.verify import forecasts as raw
from v19.bench import details,ROOT,write,digest,frame,reference
from v9.fusion import tiny_scores
import pandas as pd
import numpy as np
import json
OUT=ROOT/'results_v87/networks'
NAMES=['tiny85','tiny86','engage85','engage86']
def main():
    ref=reference()
    scores=[]
    for i in range(5):
        b=Boundary(i,labels=True)
        p,h=norm(b).astype(float).T
        a,c=raw(b).astype(float).T
        scores.append(frame(b,dict(tiny85=p*h,tiny86=a*(1+2*c),engage85=p,engage86=a,tiny6=tiny_scores(b.d)),ref))
    df=pd.concat(scores,ignore_index=True)
    v6=pd.read_csv(ROOT/'results_v66/families/per_query.csv.gz',usecols=['query_index','tiny_v6'],float_precision='round_trip').set_index('query_index')
    np.testing.assert_array_equal(v6.loc[df.query_index,'tiny_v6'],df.tiny6)
    for k in NAMES:write(OUT/f'{k}.json',details(df.rename(columns={k:'candidate'})))
    df.to_csv(OUT/'per_query.csv.gz',index=False)
    records=[]
    for x,y in [('tiny85','tiny6'),('tiny86','tiny6'),('tiny85','tiny86'),('tiny85','engage85'),('tiny86','engage86')]:
        s=details(df.drop(columns='v15').rename(columns={x:'candidate',y:'v15'}))
        for dt,v in [*s['days'].items(),*[(k,s[k]) for k in ('all','late','contacts')]]:
            dif=v['vs_v15']
            records.append(dict(model=x,reference=y,period=dt,n=v['n'],ndcg=v['candidate'],prior=v['v15'],
                delta=dif['mean'],low95=dif['ci95'][0],high95=dif['ci95'][1],weighted_delta=v['weighted_vs_v15']['mean']))
    tab=pd.DataFrame(records)
    tab.to_csv(OUT/'individual.csv',index=False)
    print(tab[tab.period=='all'].to_string(index=False))
if __name__=='__main__':main()
