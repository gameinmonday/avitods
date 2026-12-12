"""Remove an original V240 bonus before reallocating score levels, without a new shift."""
import numpy as np
import pandas as pd
from v255.market import ROOT,read
from v255.features import national,features
from v255.cluster_screen import market_views,clusters
from v250.base import score as reference,dataset,v225,archived,shifts,devices,changes,PreparedNDCG
from v200.evaluate import observe
OUT=ROOT/'results_v255/counter'
NAMES=['undo','premium','covered','triple']

def gates(b,a,x,y,c):
    v=features(b,a,x,y)
    g=market_views(b,a,x,y,c)
    original=changes(a,y)['demand']
    low=v['enough']&v['cheap']&v['strong']
    rules=dict(undo=low,premium=low&(v['post']>0),covered=v['enough'],triple=low&g['cluster'])
    return original,{k:np.where((original>0)&mask,0.,original) for k,mask in rules.items()}

def recompute(b,prior,sku,base,original,adjusted):
    check=archived(b,prior,original)+sku
    np.testing.assert_allclose(check,base,rtol=0.,atol=2.e-15)
    batches={k:archived(b,prior,d)+sku for k,d in adjusted.items()}
    for k,d in adjusted.items():
        assert ((d==original)|((d==0)&(original>0))).all()
    return batches

def score(b,a,s,gap=False):
    key='gap' if gap else str(b.d.name)
    prior=v225(key)
    sku=shifts(b,a,devices(b))['penalty']
    d,g=gates(b,a,read(key),national(key),clusters(key))
    return recompute(b,prior,sku,s,d,g)

def evaluate(day):
    assert day in (0,1,2)
    b,a,_=dataset(day)
    s=reference(b)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    v=observe(b,m,ok,s)
    rank=np.arange(len(s))-np.repeat(b.starts,b.sizes)
    before=np.lexsort((b.d.item,-s,b.d.group))
    position=np.empty(len(s),int)
    position[before]=rank
    rows=[]
    for k,p in score(b,a,s).items():
        after=np.lexsort((b.d.item,-p,b.d.group))
        diff=observe(b,m,ok,p)-v
        x=diff[:,0]
        rows.append(dict(day=day,name=k,n=len(x),total=x.sum(),variance=x@x,contacts=diff[:,1].sum(),
             slots=diff[:,3].sum(),changed_sets=((rank<10)&(position[after]>=10)).sum(),
             leaders=(after[b.starts]!=before[b.starts]).sum(),
             wins=(x>1.e-14).sum(),losses=(x< -1.e-14).sum()))
    print('done',day,flush=True)
    return rows

if __name__=='__main__':
    dest=OUT/'early';dest.mkdir(parents=True,exist_ok=True)
    t=pd.DataFrame([row for day in range(3) for row in evaluate(day)])
    t.to_csv(dest/'daily.csv',index=False)
    g=t.groupby('name').sum().drop(columns='day')
    g['gain']=g.total/g.n;g['contact']=g.contacts/g.n
    g['se']=np.sqrt(g.variance)/g.n;g['z']=g.gain/g.se
    g=g.join(t.assign(delta=t.total/t.n).pivot(index='name',columns='day',values='delta'))
    g.to_csv(dest/'summary.csv')
    key=['gain','se','contact',0,1,2]
    g[key]*=1.e6
    print(g.sort_values('z',ascending=False)[key+['z','leaders','changed_sets','wins','losses']].round(2).to_string())
