"""Measure sensitivity to repeated queries and categories using only OOF NDCG vectors."""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from v27.uncertainty import ci
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v205/concentration'
def read(version,group):
    return pd.read_csv(ROOT/f'results_v{version}/{group}/per_query.csv.gz',float_precision='round_trip').set_index('query_index')
def labels():
    table=read(201,'sequence')[['day','follow']].rename(columns={'follow':'v201'})
    for v,path,name in [(183,'families','expensive'),(194,'interval','following'),(198,'slate','reordered'),(199,'middle','middle')]:
        other=read(v,path).loc[table.index]
        np.testing.assert_array_equal(other.day,table.day)
        table[f'v{v}']=other[name]
    extra=read(205,'coupled').loc[table.index]
    np.testing.assert_array_equal(extra.day,table.day)
    for k in ['joint','guard','common','combined']:table[k]=extra[k]
    clusters=pd.read_csv(ROOT/'results_v21/audit/clusters.csv.gz').set_index('query_index').loc[table.index]
    np.testing.assert_array_equal(clusters.day,table.day)
    table['component']=clusters.component
    g=np.load(ROOT/'cache/g_train.npy',mmap_mode='r')
    starts=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
    np.testing.assert_array_equal(g[starts],np.arange(len(starts)))
    wanted=np.zeros(len(g),bool)
    wanted[starts[table.index]]=True
    kept=[]
    for frame in pd.read_csv(ROOT/'data/train.csv.gz',usecols=['day','category','query'],keep_default_na=False,chunksize=200000):
        selected=frame[wanted[frame.index]].copy()
        selected.index=g[selected.index]
        kept.append(selected)
    details=pd.concat(kept).loc[table.index]
    np.testing.assert_array_equal(details.day,table.day)
    assert len(details)==31292
    table['category']=details.category
    table['query']=details['query'].map(lambda x:' '.join(re.findall(r'[а-яa-z0-9]+',x.lower().replace('ё','е'))))
    return table
def info(x,keys):
    grp=pd.factorize(keys)[0]
    score=np.bincount(grp,weights=x)
    count=np.bincount(grp)
    assert (count>0).all() and len(count)>=2
    leave=(x.sum()-score)/(len(x)-count)
    p=ci(x,np.ones(len(x)),grp)
    base=dict(n=len(x),groups=len(count),nonzero=int((abs(score)>1e-14).sum()),mean=x.mean(),
              low95=p['ci95'][0],high95=p['ci95'][1],min_after_omission=leave.min(),max_after_omission=leave.max(),
              positive_omissions=int((leave>0).sum()),largest_gain=score.max()/len(x),largest_loss=score.min()/len(x))
    return base
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    table=labels()
    rows=[]
    for label,q in [('all',table),('early',table[table.day<3]),('late',table[table.day>=3])]:
        keys=dict(component=pd.MultiIndex.from_frame(q[['day','component']]),query=q['query'],category=q.category,day=q.day)
        for k,r in [('v194','v183'),('v198','v183'),('v201','v183'),('v199','v198'),*[(k,'v201') for k in ['joint','guard','common','combined']]]:
            delta=(q[k]-q[r]).to_numpy()
            for field,groups in keys.items():
                rows.append(dict(period=label,model=k,reference=r,cluster=field,**info(delta,groups)))
    report=pd.DataFrame(rows)
    report.to_csv(OUT/'omissions.csv',index=False)
    print(report.query("period=='all' and cluster in ['category','query','day']")[['model','cluster','groups','nonzero','mean','min_after_omission','max_after_omission']].to_string(index=False))
if __name__=='__main__':main()
