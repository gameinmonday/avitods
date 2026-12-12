"""Early-only support and alignment of an auxiliary repeat-view task."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v239'
FEATURES=['price_rank','low','high','median','price_freq','round','age','title','digits','cyrillic','caps',
          'all_terms','first','precision','num','model','new','original','set','parts','stock',
          'duplicate','extra','special','peer_price','peer_diff','trigger_pctr','noise']
def signals(b,a,idx):
    # The transfer features deliberately exclude direct item-view counts, time
    # since last view, aggregate history counts and the buyer's median price.
    part='test' if b.d.name=='test' else 'train'
    rows=b.d.rows[idx]
    t=np.load(ROOT/f'cache/text_{part}.npy',mmap_mode='r')[rows]
    u=np.load(ROOT/f'cache/context_{part}.npy',mmap_mode='r')[rows]
    v=a[idx]
    p=v[:,1]
    d=(np.log1p(p)-v[:,26]).clip(-2.,2.)
    cols=[2*v[:,23]-1.,np.maximum(-d-.25,0),np.maximum(d-.25,0),np.exp(-abs(d)/.4),
           np.sqrt(v[:,41]),p%1000==0,v[:,28]*2.-1.,t[:,1]/30.,t[:,6]*3.,t[:,5],t[:,4]*2.,
           t[:,19],t[:,14],t[:,10],(t[:,23]>0)&(t[:,25]>=1.),t[:,26],
           t[:,27],t[:,28],t[:,29],t[:,30],t[:,31],np.log1p(u[:,8]),
           u[:,1],1.-u[:,6],u[:,10],u[:,11],v[:,16],abs(v[:,17])]
    x=np.column_stack(cols)
    assert x.shape==(len(idx),len(FEATURES))
    return np.nan_to_num(x).clip(-3.,3.)
def evaluate(b,a,label,observed,event):
    idx=np.flatnonzero(observed)
    x=signals(b,a,idx)
    g,inv,cnt=np.unique(b.d.group[idx],return_inverse=True,return_counts=True)
    t=np.bincount(inv,weights=event[idx].astype(float))
    mixed=(t>0)&(t<cnt)
    y=event[idx].astype(float)
    delta=y-(t/cnt)[inv]
    vals=np.zeros((len(g),x.shape[1]))
    np.add.at(vals,inv,x*delta[:,None])
    v=vals.sum(0);ss=(vals*vals).sum(0)
    info=dict(day=int(b.d.name),task=label,observed=len(idx),events=int(y.sum()),slates=len(g),
        mixed=int(mixed.sum()),mixed_rows=int(cnt[mixed].sum()),mixed_events=int(t[mixed].sum()))
    result=[dict(day=int(b.d.name),task=label,feature=name,total=d,ss=s) for name,d,s in zip(FEATURES,v,ss)]
    return info,result
def run():
    from v233.base import dataset
    rows=[];results=[]
    for day in (0,1,2):
        b,a,z=dataset(day)
        seen=a[:,8]>0
        repeat=a[:,8]>1
        acted=b.d.y>0
        contact=b.d.y==3
        for label,obs,y in [('repeat',seen,repeat),('conversion',acted,contact),
            ('contact',np.ones(len(a),bool),contact),('engagement',np.ones(len(a),bool),acted)]:
            info,vals=evaluate(b,a,label,obs,y)
            rows.append(info);results.extend(vals)
        del b,a,z
    f=pd.DataFrame(rows)
    f.to_csv(OUT/'support.csv',index=False)
    m=pd.DataFrame(results);m.to_csv(OUT/'alignment_daily.csv',index=False)
    s=m.groupby(['task','feature'])[['total','ss']].sum().reset_index()
    s['z']=s.total/np.sqrt(s.ss.clip(lower=1.e-12))
    t=s.pivot(index='feature',columns='task',values='z')
    t.to_csv(OUT/'alignment.csv')
    print(f.to_string(index=False))
    print(t.round(2).to_string())
if __name__=='__main__':run()
