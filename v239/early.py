"""Score transfer against the paired no-transfer control on D1 and D2."""
from v239.policy import np,inputs,priors,predictions,apply
from v239.material import OUT,forecasts,nuisance
from v239.train import load,torch
from v238.assign import assign
from v237.diagnose import graph
from v233.base import current,dataset,pd,PreparedNDCG
import resource

def skill(b,a,s,h,pred,which,day):
    # Diagnostics on the observed historical and clicked subsets are never
    # consumed by the ranking functions.
    prior=priors(b,s,h)
    mark=prior[:,1]+.50*pred[:,:,1].mean(0,dtype=float)
    results=[]
    for name,pool,yes,raw in [
        ('conversion',b.d.y>0,b.d.y==3,mark),('repeat',a[:,8]>0,a[:,8]>1,pred[:,:,2].mean(0,dtype=float))]:
        if name=='repeat' and which=='control':continue
        idx=np.flatnonzero(pool)
        groups,inv,sizes=np.unique(b.d.group[idx],return_inverse=True,return_counts=True)
        count=np.bincount(inv,weights=yes[idx]).astype(np.int32)
        mixed=(count>0)&(count<sizes)
        selected=idx[mixed[inv]]
        n=count[mixed]
        end=sizes[mixed].cumsum()
        labels=yes[selected]
        counts=np.column_stack([n,np.zeros_like(n)])
        cols={which:raw[selected]}
        if which=='multi':
            cols['flat']=np.zeros(len(selected))
            if name=='conversion':cols['v6']=prior[selected,1]
        for key,z in cols.items():
            po,pc,lz=assign(end,z,np.zeros(len(z)),counts=counts)
            results.append(dict(day=day,task=name,method=key,n=len(n),events=n.sum(),
                 nll=(lz.sum()-z[labels].sum())/len(n),brier=np.mean((po-labels)**2)))
    return results

def run():
    torch.set_num_threads(1)
    rows=[];stats=[]
    for day in [1,2]:
        b,a,z=dataset(day)
        s=current(b,a,z)
        h=forecasts(b)
        x=inputs(b,a)
        model=load(day)
        u=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        ok=u.ideal>0
        y=b.d.y.astype(float)
        ref=u.per_query(s)[ok]
        den=np.repeat(u.ideal.clip(min=1.),b.sizes)
        _,r=graph(b,s)
        def discount(k):return np.where(k<10,1./np.log2(2+k),0.)
        baseline=discount(r)
        for which in ['multi','control']:
            t,pred=predictions(b,s,x,h,model,which)
            stats.extend(skill(b,a,s,h,pred,which,str(day)))
            del pred
            names=['pair','confident','certain']+(['decisive','interest'] if which=='multi' else [])
            for k in names:
                for first in [1,2]:
                    v,meta=apply(b,s,t,k,first)
                    # Direct change in discounted positions, independent of the model loss.
                    _,p=graph(b,v)
                    assert np.all(abs(p-r)<=1) and np.all((p<10)==(r<10))
                    change=(discount(p)-baseline)*y/den
                    delta=np.add.reduceat(change,b.starts)[ok]
                    np.testing.assert_allclose(delta,u.per_query(v)[ok]-ref,rtol=0.,atol=2.e-15)
                    rows.append(dict(day=day,network=which,term=k,first=first,n=len(ref),
                        queries=meta['queries'],exchanges=meta['exchanges'],gain=delta.sum(),contact=change[y==3].sum(),
                        wins=int((delta>1.e-14).sum()),losses=int((delta< -1.e-14).sum()),
                        touched=int(((r!=p)&(y==3)).sum())))
            print(day,which,'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
        del b,a,z,s,h,x,model
    daily=pd.DataFrame(rows);cols=['network','term','first']
    daily.to_csv(OUT/'screen_daily.csv',index=False)
    m=daily.groupby(cols).sum().drop(columns='day')
    m[['gain','contact']]=m[['gain','contact']].div(m.n,axis=0)*1.e6
    frame=m.join(daily.assign(delta=daily.gain/daily.n*1.e6).pivot(index=cols,columns='day',values='delta'))
    frame.to_csv(OUT/'screen.csv')
    scores=pd.DataFrame(stats);scores.to_csv(OUT/'diagnostic.csv',index=False)
    print(frame.round(2).to_string())
    print(scores.round(6).to_string())
if __name__=='__main__':run()
