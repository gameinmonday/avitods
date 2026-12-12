"""Descriptive decomposition of two frozen policies with contacts replaced by opens."""
from pathlib import Path
import numpy as np
import pandas as pd
from v238.predict import predict as posterior
from v239.hybrid import subset,load,assess
from v239.model import forecast,torch
from v239.material import inputs,OUT,ROOT
from v237.diagnose import graph,discount,forecasts
from v233.base import current,dataset,read,PreparedNDCG

def rows(day,gap=False):
    key='gap' if gap else str(day)
    b,a,z=dataset(day)
    s=read('gap') if gap else current(b,a,z)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    base=m.per_query(s)[ok]
    qids=np.repeat(np.arange(len(b.starts)),b.sizes)
    positives=np.add.reduceat((b.d.y>0).astype(int),b.starts)
    contacts=np.add.reduceat((b.d.y==3).astype(int),b.starts)
    assert np.array_equal(ok,positives>0)
    if day:
        length=1 if gap else min(day,3)
        h=forecasts(b,gap)
        v=posterior(b,a,s,h,subset(length))
        outputs=forecast(inputs(b,a),load(length)['multi'])
        w=assess(b,s,v,h,outputs)['affirm']
    else:v=w=s
    order,rank=graph(b,s)
    result=[]
    for model,directory,p in [('posterior','results_v238/slate',v),('affirm','results_v239/transfer',w)]:
        path=ROOT/directory/('gap_query.csv.gz' if gap else 'per_query.csv.gz')
        ref=pd.read_csv(path,float_precision='round_trip').set_index('query_index').loc[m.group_ids[ok],model]
        np.testing.assert_allclose(m.per_query(p)[ok],ref,atol=2.e-15,rtol=0.)
        # A downward move identifies one disjoint adjacent swap.
        where=np.flatnonzero(s[order]>p[order])
        high=order[where];low=order[where+1]
        r=rank[high]+1
        assert np.all(r<=9)
        np.testing.assert_array_equal(s[high],p[low]);np.testing.assert_array_equal(s[low],p[high])
        g=qids[high]
        np.testing.assert_array_equal(g,qids[low])
        upper=b.d.y[high].astype(float);lower=b.d.y[low].astype(float)
        step=1./np.log2(1+r)-1./np.log2(2+r)
        den=m.ideal[g].clip(min=1.)
        real=step*(lower-upper)/den
        binary=step*((lower>0).astype(float)-(upper>0))/discount(positives[g]).clip(min=1.)
        direct=step*3.*((lower==3).astype(float)-(upper==3))/den
        verify=np.bincount(g,weights=real,minlength=len(ok))[ok]
        np.testing.assert_allclose(verify,ref-base,atol=2.e-15,rtol=0.)
        affected=(upper==3)|(lower==3)
        dimensions={'all':np.ones(len(g),bool),'one_action':positives[g]==1,
            'multiple_actions':positives[g]>1,'contact_query':contacts[g]>0,
            'without_contact':contacts[g]==0,'moved_contact':affected,
            'other_contact':(contacts[g]>0)&~affected}
        dimensions.update({f'slot_{k}':r==k for k in range(1,10)})
        for category,take in dimensions.items():
            result.append(dict(day=key,model=model,segment=category,n=int(ok.sum()),exchanges=int(take.sum()),
                positive_query_pairs=int((take&ok[g]).sum()),contacts=int(((upper[take]==3).sum()+(lower[take]==3).sum())),
                up=int((take&(lower==3)).sum()),down=int((take&(upper==3)).sum()),
                nonzero=int((take&(abs(real)>1.e-14)).sum()),actual=real[take].sum(),binary=binary[take].sum(),
                direct=direct[take].sum(),extra=(real[take]-binary[take]).sum()))
    print('checked',key,flush=True)
    return result

def run():
    torch.set_num_threads(1)
    records=[]
    for d in range(5):records.extend(rows(d))
    records.extend(rows(4,True))
    d=pd.DataFrame(records)
    d.to_csv(OUT/'impact_daily.csv',index=False)
    all_rows=[]
    for k,data in [('all',d[d.day!='gap']),('late',d[d.day.isin(['3','4'])]),('gap',d[d.day=='gap'])]:
        u=data.drop(columns='day').groupby(['model','segment']).sum().reset_index()
        for col in ['actual','binary','direct','extra']:u[col]=u[col]/u.n*1.e6
        u['period']=k
        all_rows.append(u)
    t=pd.concat(all_rows,ignore_index=True)
    t.to_csv(OUT/'impact.csv',index=False)
    print(t.query("model=='posterior' and (segment=='all' or period=='all')").round(3).to_string(index=False))
if __name__=='__main__':run()
