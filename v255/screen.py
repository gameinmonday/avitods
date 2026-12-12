"""Restrict rule choice to exploratory D0–2 and the original .10 shift."""
import numpy as np
import pandas as pd
from v255.features import observations
from v240.screen import zones
from v250.base import score,dataset,ROOT,PreparedNDCG
from v200.evaluate import compact,observe
OUT=ROOT/'results_v255/early'

def signs(v):
    ok=v['usable']&v['enough']
    matched=v['matched']&ok
    cheap=v['cheap']&ok
    low=cheap&v['strong']
    extreme=ok&(v['gap']< -1.)
    apparent=low&v['matched']&(v['base']>0)
    clean=(v['maximum']>=.7)&(v['value_dev']<.5)
    premium=v['post']
    return dict(active=-1.*low,cheap=-1.*cheap,extreme=-1.*extreme,
          repeated=-1.*apparent,intrinsic=-1.*(low&~apparent),
          high_market=-1.*(low&matched&(premium>0)),index=-np.tanh(premium)*matched,
          interest=v['interest']*matched*~clean,corroborated=-1.*(low&extreme))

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
    values=signs(observations(str(day),b,a))
    rows=[]
    for key,v in values.items():
        for area in ['free','ten','inner']:
            p=apply(.10*v[ix],area)
            diff=observe(sub,metric,valid,p)-ref
            if area!='free':assert not diff[:,2:].any()
            d=diff[:,0]
            rows.append(dict(day=day,name=key,area=area,n=len(d),total=d.sum(),variance=d@d,
                       contacts=diff[:,1].sum(),contact_slots=diff[:,3].sum(),rows=np.count_nonzero(v),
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
    print(g.sort_values('z',ascending=False)[key+['z','contact_slots','wins','losses']].round(2).to_string())
