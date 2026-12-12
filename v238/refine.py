"""Exploratory D1–2 test of pairwise concentration of evidence."""
from v238.early import (OUT,ROOT,pd,np,fit,components,variants,inputs,history,record,context,forecasts,graph,
                           current,dataset,write,rank,PreparedNDCG,perf_counter)
from v237.model import pair_swaps,edges

def contrasts(b,s,t,x,hp,model):
    # Is there corroborating engagement and conversion evidence within this
    # specific pair? Compare conditional log odds using the *joint* covariance.
    i,j,r=edges(b,s,maximum=9)
    margin=s[i]-s[j]
    q=t['effect'][j]-t['effect'][i]
    e=t['engagement'][j]-t['engagement'][i]
    v=q+.25*e-margin
    take=(v>0)&(q>0)&(e>0)
    i=i[take];j=j[take];r=r[take];merit=v[take]
    d=x[j].astype(float)-x[i]
    signal=d@model['coef'][1]
    uncertainty=np.sqrt(np.einsum('ij,ij->i',d@model['posterior'],d).clip(min=0))
    certain=signal>uncertainty
    logit=np.log(hp[:,:,2].clip(min=1.e-10))-np.log(hp[:,:,1].clip(min=1.e-10))
    preferred=logit[:,j]>logit[:,i]
    consensus=preferred.sum(0)>=2
    vote=preferred.all(0)
    mass=(t['active'][j]+t['active'][i])*(1./np.log2(1+r)-1./np.log2(2+r))
    P=dict(i=i,j=j,r=r,mass=mass)
    for name,ok in [('agreement',signal>0),('posterior',certain),('heads',consensus),
                    ('joint',consensus&certain),('unanimous',vote),('robust',vote&certain)]:
        yield name,pair_swaps(b,s,P,np.where(ok,merit,-np.inf),1,9)[0]
    upgrade=t['mark']>t['sd']
    initial=variants(t)['corroborated']
    for name,d in [('promote',np.maximum(initial,0.)),('supported',np.maximum(initial,0.)*upgrade)]:
        yield name,rank(b,s,d,'ten')
def evaluate(b,s,t,x,hp,m):
    metric=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=metric.ideal>0
    y=b.d.y.astype(float)
    ref=metric.per_query(s)[ok]
    den=np.repeat(metric.ideal.clip(min=1.),b.sizes)
    _,r=graph(b,s)
    def discount(k):return np.where(k<10,1./np.log2(2+k),0.)
    baseline=discount(r)
    for label,v in contrasts(b,s,t,x,hp,m):
        _,p=graph(b,v)
        assert np.all((r<10)==(p<10))
        change=(discount(p)-baseline)*y/den
        delta=np.add.reduceat(change,b.starts)[ok]
        np.testing.assert_allclose(delta,metric.per_query(v)[ok]-ref,rtol=0.,atol=2.e-15)
        affected=(r!=p)&(r<10)
        yield dict(day=int(b.d.name),term=label,n=len(ref),rows=int(affected.sum()),
            queries=int(np.logical_or.reduceat(affected,b.starts).sum()),
            gain=delta.sum(),contact=change[y==3].sum(),wins=int((delta>1.e-14).sum()),
            losses=int((delta< -1.e-14).sum()),touched=int((affected&(y==3)).sum()))
def run():
    data=[history(0)];rows=[]
    for d in [1,2]:
        fit0=perf_counter()
        m=fit(data)
        b,a,z=dataset(d)
        s=current(b,a,z)
        h=forecasts(b);x=inputs(b,a,s,h);g=context(b,h)
        t=components(b,x,g,m)
        rows.extend(evaluate(b,s,t,x,h,m))
        data.append(record(b,x,g))
        print(d,perf_counter()-fit0,flush=True)
        del b,a,z,s,h,x,g,t,m
    u=pd.DataFrame(rows)
    u.to_csv(OUT/'refined_daily.csv',index=False)
    m=u.groupby('term').sum().drop(columns='day')
    m[['gain','contact']]=m[['gain','contact']].div(m.n,axis=0)*1.e6
    frame=m.join(u.assign(delta=u.gain/u.n*1.e6).pivot(index='term',columns='day',values='delta'))
    frame.to_csv(OUT/'refined.csv')
    print(frame.round(2).to_string())
if __name__=='__main__':run()
