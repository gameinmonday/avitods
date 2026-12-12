"""Chronological development on D0–2 only."""
from v238.material import NAMES,forecasts,inputs,record,context,history
from v238.model import fit,report,components,variants,metrics
from v238.assign import ROOT,OUT,np
from v233.base import current,dataset,write,pd,PreparedNDCG,rerank,middle
from v237.diagnose import graph
from time import perf_counter

def rank(b,s,d,policy):
    if policy=='full':return s+d
    if policy=='ten':return rerank(b,s,d)
    if policy=='middle':return middle(b,s,d)
    raise ValueError(policy)
def score(b,s,t,day):
    u=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=u.ideal>0
    y=b.d.y.astype(float)
    ref=u.per_query(s)[ok]
    den=np.repeat(u.ideal.clip(min=1.),b.sizes)
    _,r=graph(b,s)
    def discount(k):return np.where(k<10,1./np.log2(2+k),0.)
    baseline=discount(r)
    results=[];detail=[]
    for term,d in variants(t).items():
        for policy in ['middle','ten','full']:
            v=rank(b,s,d,policy)
            _,p=graph(b,v)
            change=(discount(p)-baseline)*y/den
            delta=np.add.reduceat(change,b.starts)[ok]
            np.testing.assert_allclose(delta,u.per_query(v)[ok]-ref,rtol=0.,atol=2.e-15)
            affected=(r!=p)&((r<10)|(p<10))
            results.append(dict(day=day,term=term,policy=policy,n=len(ref),rows=int(affected.sum()),
                queries=int(np.logical_or.reduceat(affected,b.starts).sum()),
                gain=delta.sum(),contact=change[y==3].sum(),wins=int((delta>1.e-14).sum()),
                losses=int((delta< -1.e-14).sum()),touched=int((affected&(y==3)).sum())))
            if policy=='full':
                for k in range(10):
                    diff=((p==k).astype(float)-(r==k).astype(float))*y/den
                    detail.append(dict(day=day,term=term,rank=k+1,
                        gain=diff.sum()*discount(k),contact=diff[y==3].sum()*discount(k)))
    return results,detail

def run():
    data=[history(0)]
    rows=[];details=[];summary=[]
    for day in (1,2):
        t0=perf_counter()
        m=fit(data);u=report(m)
        write(OUT/f'early_{day}.json',u)
        print('fitted',day,u['n'],u['contacts'],u['tail'],u['iterations'],perf_counter()-t0,flush=True)
        b,a,z=dataset(day)
        s=current(b,a,z)
        h=forecasts(b);x=inputs(b,a,s,h);g=context(b,h)
        t=components(b,x,g,m)
        print('forecast',day,{k:np.quantile(v,[.05,.5,.95]).round(6).tolist() for k,v in t.items()},perf_counter()-t0,flush=True)
        summary.extend(metrics(b,x,m,day))
        d,q=score(b,s,t,day)
        rows.extend(d);details.extend(q)
        data.append(record(b,x,g))
        print('evaluated',day,perf_counter()-t0,flush=True)
        del b,a,z,s,h,x,g,t,m
    cols=['term','policy']
    daily=pd.DataFrame(rows)
    daily.to_csv(OUT/'screen_daily.csv',index=False)
    m=daily.groupby(cols).sum().drop(columns='day')
    m[['gain','contact']]=m[['gain','contact']].div(m.n,axis=0)*1.e6
    frame=m.join(daily.assign(delta=daily.gain/daily.n*1.e6).pivot(index=cols,columns='day',values='delta'))
    frame.to_csv(OUT/'screen.csv')
    pd.DataFrame(details).to_csv(OUT/'slotted.csv',index=False)
    scores=pd.DataFrame(summary)
    scores.to_csv(OUT/'conversion.csv',index=False)
    print(frame.round(2).to_string())
    print(scores.round(6).to_string())
if __name__=='__main__':run()
