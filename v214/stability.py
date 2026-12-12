"""Profile coverage on unlabeled impressions, and sensitivity of fixed OOF predictions to omissions."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v214/stability'
def load(key,part):
    return np.load(ROOT/f'cache/{key}_{part}.npy',mmap_mode='r')
def frame(part):
    group=load('g',part)
    starts=np.r_[0,np.flatnonzero(group[1:]!=group[:-1])+1]
    np.testing.assert_array_equal(group[starts],np.arange(len(starts)))
    x=load('X',part)
    day=load('day',part)[starts]
    mixed=np.zeros(len(day),bool)
    low=lambda col,empty:np.minimum.reduceat(np.nan_to_num(x[:,col],nan=empty),starts)
    high=lambda col,empty:np.maximum.reduceat(np.nan_to_num(x[:,col],nan=empty),starts)
    for j in [9,12,13]:mixed|=low(j,-1.e9)!=high(j,-1.e9)
    known=mixed&(low(9,0)>0)
    return pd.DataFrame(dict(day=day,category=x[starts,3].astype(int),mixed=mixed,all_known=known,
            some_blank=mixed&~known,recent=mixed&(low(12,np.inf)<24.),seen=mixed&(high(8,0)>0)))
def coverage():
    records=[]
    train=frame('train')
    for key,table in [('train',train),('test',frame('test'))]:
        for day,f in [*table.groupby('day'),('all',table)]:
            records.append(dict(source=key,day=str(day),queries=len(f),mix_fraction=f.mixed.mean(),
                                **{k:int(f[k].sum()) for k in ['mixed','all_known','some_blank','recent','seen']}))
    t=pd.DataFrame(records)
    t.to_csv(OUT/'coverage.csv',index=False)
    print(t.to_string(index=False),flush=True)
    return train
def omission(diff,field):
    keys=pd.factorize(field)[0]
    gains=np.bincount(keys,weights=diff)
    sizes=np.bincount(keys)
    leave=(diff.sum()-gains)/(len(diff)-sizes)
    return dict(n=len(diff),groups=len(gains),active=int(np.sum(abs(gains)>1.e-14)),mean=diff.mean(),min_after_omission=leave.min(),
          max_after_omission=leave.max(),positive_omissions=int((leave>0).sum()),largest_gain=gains.max()/len(diff),largest_loss=gains.min()/len(diff))
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    info=coverage()
    components=pd.read_csv(ROOT/'results_v21/audit/clusters.csv.gz').set_index('query_index')
    omission_rows=[];support=[]
    for version,folder,names in [(211,'profiles',['balanced','level','personal','guard','history']),(214,'order',['between','first','level','balanced'])]:
        t=pd.read_csv(ROOT/f'results_v{version}/{folder}/per_query.csv.gz',float_precision='round_trip').set_index('query_index')
        details=info.loc[t.index].copy()
        np.testing.assert_array_equal(t.day,details.day)
        details['component']=components.loc[t.index,'component']
        for k in names:
            d=t[k]-t.v209
            assert np.max(np.abs(d[~details.mixed]))<1.e-14
            for period,q in [('all',details),('late',details[details.day>=3])]:
                changes=d.loc[q.index]
                for label in ['mixed','all_known','some_blank','recent','seen']:
                    use=q[label]
                    x=changes[use].to_numpy()
                    support.append(dict(version=version,model=k,period=period,group=label,n=len(q),matched=len(x),delta=x.sum()/len(q),
                              wins=int((x>1e-14).sum()),losses=int((x< -1e-14).sum())))
                levels=dict(category=q.category,day=q.day,component=pd.MultiIndex.from_frame(q[['day','component']]))
                for key,field in levels.items():omission_rows.append(dict(version=version,model=k,period=period,cluster=key,**omission(changes.to_numpy(),field)))
    s=pd.DataFrame(support)
    s.to_csv(OUT/'support.csv',index=False)
    f=pd.DataFrame(omission_rows)
    f.to_csv(OUT/'omissions.csv',index=False)
    print(f[f.period=='all'].pivot(index=['version','model'],columns='cluster',values='min_after_omission').mul(1.e6).round(2).to_string())
if __name__=='__main__':main()
