"""Descriptive concentration of already evaluated local effects. No candidate selection."""
import numpy as np
import pandas as pd
from v240.build import ROOT,raw
BASE=ROOT/'results_v248/stack'
OUT=ROOT/'results_v255'

def load(folder,cold):
    return pd.read_csv(folder/('gap_query.csv.gz' if cold else 'per_query.csv.gz'),
                       float_precision='round_trip').set_index('query_index')

def keys():
    g=raw('g')
    start=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
    frame=pd.DataFrame(index=g[start])
    frame['day']=raw('day')[start]
    frame['query']=np.load(ROOT/'nn_cache/train_query.npy',mmap_mode='r')[start]
    data=raw('X')
    frame['category']=data[start,3].astype(int)
    frame['location']=data[start,4].astype(int)
    frame['market']=frame.category*(1<<32)+frame.location
    np.testing.assert_array_equal(data[:,4],frame.location.to_numpy()[g])
    return frame

def run():
    data=keys();records=[]
    for family,folder in [('local',OUT/'order'),('clusters',OUT/'clusters/order'),('counter',OUT/'counter/order')]:
        table=pd.read_csv(folder/'vs_v248.csv').set_index(['model','period'])
        for cold in [False,True]:
            frame=load(folder,cold)
            baseline=load(BASE,cold).loc[frame.index]
            x=data.loc[frame.index].copy()
            labels=[('gap',x)] if cold else [*x.groupby('day'),('all',x),('late',x[x.day>=3])]
            for period,f in labels:
                for k in table.index.get_level_values('model').unique():
                    d=frame.loc[f.index,k]-baseline.loc[f.index,'penalty']
                    assert abs(d.mean()-table.at[(k,str(period)),'delta'])<1.e-14
                    row=dict(family=family,model=k,period=period,n=len(d),delta=d.mean(),
                             positive=(d>1.e-14).sum(),negative=(d< -1.e-14).sum())
                    for level in ['query','category','location','market']:
                        groups=d.groupby(f[level]).agg(['sum','size'])
                        omitted=(d.sum()-groups['sum'])/(len(d)-groups['size'])
                        row['worst_without_one_'+level]=omitted.min()
                        row['best_without_one_'+level]=omitted.max()
                        row['positive_'+level]=(groups['sum']>1.e-14).sum()
                        row['negative_'+level]=(groups['sum']< -1.e-14).sum()
                    xsort=np.sort(d)
                    row['trimmed']=xsort[3:-3].mean()
                    records.append(row)
    report=pd.DataFrame(records)
    report.to_csv(OUT/'stability.csv',index=False)
    subset=report[(report.period.isin(['all','late','gap']))&report.model.isin(['repeated','high_market','premium','covered','triple'])]
    cols=['delta','trimmed','worst_without_one_location','worst_without_one_category','worst_without_one_query']
    print((subset.set_index(['family','model','period'])[cols]*1.e6).round(2).to_string())

if __name__=='__main__':run()
