"""Location-pair and clustered market indices. D0–2 only for choosing the rule."""
import numpy as np
import pandas as pd
from v255.market import ROOT,read
from v255.cluster_index import read as clusters
from v255.features import center,national
from v250.base import dataset,score,PreparedNDCG
from v200.evaluate import observe,compact
from v240.screen import zones
OUT=ROOT/'results_v255/clusters/early'

def market_views(b,a,x,y,c):
    # x is the single market, y the pooled national index and c the small
    # location cluster. An unlinked location inherits x to avoid changes
    # caused solely by a different hash namespace.
    link=c['n']>=128
    local=(x[:,0]>=5)
    available=np.where(link,(c['n']&127)>=5,local)
    typical=np.where(link,c['median'],x[:,5]).astype(float)
    ref=y[:,8].astype(float)
    local_value=x[:,5].astype(float)
    low=(x[:,7]<=.25)&(x[:,8]>=.75)
    shared=np.where(link,(2*c['price']<=c['n']%128)&(2*c['strength']>=3*(c['n']%128)),low)
    valid=(a[:,1]>0)&(a[:,8]==0)
    broad=y[:,0]>=5
    national_low=(y[:,10]<=.25)&(y[:,16]>=.75)&broad
    def premium(value,ok):
        m,n=center(b,value,ok)
        return (value>m)&ok, n
    regional,count=premium(typical-ref,available&broad)
    home,_=premium(local_value-ref,local&broad)
    above,both=premium(local_value-typical,local&available&link)
    base=valid&low&local
    pool=valid&shared&available
    return dict(local=base,cluster=pool,broad=national_low,regional=regional,
        home=home,above=above,linked=link,matched=both>=3,base_available=local,
        other=available)

def flags(v):
    local=v['local'];regional=v['cluster']
    return dict(cluster=regional&v['regional'],repeat=regional&v['broad'],
          durable=local&regional&v['regional']&v['home'],
          transfer=regional&~v['base_available']&v['broad'],
          nearby=local&v['above']&v['matched'],persistent=local&regional&v['broad'],
          isolated=local&v['broad']&v['linked']&v['other']&~regional)

def signs(key,b,a):
    v=market_views(b,a,read(key),national(key),clusters(key))
    return flags(v)

def screen(day):
    assert day in (0,1,2)
    b,a,_=dataset(day)
    s=score(b)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    sub,ix=compact(b,m.ideal>0)
    metric=PreparedNDCG(sub.d.group,sub.d.item,b.d.y[ix])
    valid=metric.ideal>0
    assert valid.all()
    ref=observe(sub,metric,valid,s[ix])
    apply=zones(sub,s[ix])
    values=signs(str(day),b,a)
    rows=[]
    for key,v in values.items():
        for area in ['ten','inner']:
            p=apply(-.10*v[ix],area)
            diff=observe(sub,metric,valid,p)-ref
            assert not diff[:,2:].any()
            d=diff[:,0]
            rows.append(dict(day=day,name=key,area=area,n=len(d),total=d.sum(),variance=d@d,
                       contacts=diff[:,1].sum(),rows=np.count_nonzero(v),
                       wins=(d>1.e-14).sum(),losses=(d< -1.e-14).sum()))
    print('day',day,flush=True)
    return rows

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    t=pd.DataFrame([row for day in range(3) for row in screen(day)])
    t.to_csv(OUT/'screen.csv',index=False)
    g=t.groupby(['name','area']).sum().drop(columns='day')
    g['gain']=g.total/g.n;g['contact']=g.contacts/g.n
    g['se']=np.sqrt(g.variance)/g.n;g['z']=g.gain/g.se
    g=g.join(t.assign(delta=t.total/t.n).pivot(index=['name','area'],columns='day',values='delta'))
    g.to_csv(OUT/'screen_summary.csv')
    key=['gain','se','contact',0,1,2]
    g[key]*=1.e6
    print(g.sort_values('z',ascending=False)[key+['z','rows','wins','losses']].round(2).to_string())
