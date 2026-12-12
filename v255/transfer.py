"""Descriptive D4 archive sensitivity. No fitted coefficients or additional candidate."""
import numpy as np
import pandas as pd
from v255.order import OUT,NAMES
from v255.features import features,read,national
from v255.rules import terms,order
from v250.base import dataset,score,PreparedNDCG,ROOT
from v233.base import original,ci

DEST=ROOT/'results_v255/transfer'
def one():
    b,a,_=dataset(4)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    q=original().set_index('query_index').loc[m.group_ids[ok]]
    ids=pd.MultiIndex.from_frame(q[['day','component']])
    raw={k:read(k) for k in ['4','gap']}
    nationwide={k:national(k) for k in ['4','gap']}
    scores={k:score(b,k=='gap') for k in ['4','gap']}
    saved={k:pd.read_csv(OUT/file,float_precision='round_trip').set_index('query_index').loc[q.index]
                 for k,file in [('4','per_query.csv.gz'),('gap','gap_query.csv.gz')]}
    samples=[('regular','4','4','4'),('short_local','4','gap','4'),
             ('short_national','4','4','gap'),('both_short','4','gap','gap'),
             ('cold','gap','gap','gap')]
    rows=[]
    for label,base,local,ref in samples:
        v=features(b,a,raw[local],nationwide[ref])
        active=terms(v)
        s=scores[base]
        r=order(b,s,active)
        before=m.per_query(s)[ok]
        top=lambda x:np.lexsort((b.d.item,-x,b.d.group))[b.starts][ok]
        leader=top(s)
        for k,p in r.items():
            after=m.per_query(p)[ok]
            if base==local==ref:np.testing.assert_allclose(after,saved[base][k],atol=2.e-15,rtol=0.)
            d=after-before
            shift=top(p)!=leader
            info=ci(d,np.ones(len(d)),ids)
            pos=np.sort(d)
            rows.append(dict(scenario=label,model=k,n=len(d),adjusted=(active[k][0]!=0.).sum(),
                         winner_changes=shift.sum(),delta=d.mean(),leader_slates=d[shift].sum()/len(d),
                         other_slates=d[~shift].sum()/len(d),low95=info['ci95'][0],high95=info['ci95'][1],
                         min=d.min(),max=d.max(),wins=(d>1.e-14).sum(),losses=(d< -1.e-14).sum(),
                         trimmed=pos[3:-3].mean()))
        print(label,flush=True)
    table=pd.DataFrame(rows)
    DEST.mkdir(exist_ok=True,parents=True)
    table.to_csv(DEST/'d4.csv',index=False)
    for k in ['delta','leader_slates','other_slates']:
        print(k,table.pivot(index='model',columns='scenario',values=k)[[v[0] for v in samples]].mul(1.e6).round(1))
if __name__=='__main__':one()
