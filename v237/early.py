"""Model and utility diagnostics using only D0, D1 and D2."""
from v237.model import (ROOT,OUT,np,pd,expit,forecasts,graph,record,fit,report,variants,forecasts_for_pairs,pair_swaps,post)
from v233.base import current,dataset,write,PreparedNDCG
def evaluate_contact(r,model,day):
    y=r['mark'];z=r['logit'];p=model['posterior']
    forecast,var=post.moments(r['x'],z,p)
    rows=[]
    for name,q in [('v6',expit(z)),('linear',expit(post.apply(z,p['t']))),('posterior',forecast)]:
        from sklearn.metrics import roc_auc_score
        rows.append(dict(day=day,term=name,n=len(y),contacts=int(y.sum()),expected=q.sum(),
            nll=(-y*np.log(q)-(1-y)*np.log1p(-q)).mean(),brier=np.mean((y-q)**2),auc=roc_auc_score(y,q),
            spread=np.std(q),sd=np.mean(np.sqrt(var))))
    return rows

def score(b,s,t,day):
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    y=b.d.y.astype(float)
    ok=m.ideal>0
    ref=m.per_query(s)[ok]
    den=np.repeat(m.ideal.clip(min=1.),b.sizes)
    _,rank=graph(b,s)
    def discount(r):return np.where(r<10,1./np.log2(2+r),0.)
    prior=discount(rank)
    rows=[];by_rank=[]
    for key,v in variants(t).items():
        for mode,lo,hi in [('middle',4,9),('inner',2,9),('ten',1,9),('all',1,10)]:
            now,info=pair_swaps(b,s,t,v,lo,hi)
            after=rank.copy()
            ix=np.flatnonzero(s!=now)
            if len(ix):
                _,next_rank=graph(b,now)
                after[ix]=next_rank[ix]
                assert np.all(np.abs(rank[ix]-after[ix])==1)
            change=(discount(after)-prior)*y/den
            delta=np.add.reduceat(change,b.starts)[ok]
            if key=='credible' and mode=='all':
                np.testing.assert_allclose(delta,m.per_query(now)[ok]-ref,rtol=0.,atol=2.e-15)
            rows.append(dict(day=day,term=key,mode=mode,n=len(ref),exchanges=info['exchanges'],queries=info['queries'],
                        gain=delta.sum(),contact=change[y==3].sum(),wins=int((delta>1.e-14).sum()),losses=int((delta< -1.e-14).sum()),
                        touched=int(((rank!=after)&(y==3)).sum())))
            if mode=='all':
                slot=np.maximum(rank[ix],after[ix])
                for k in range(1,11):
                    subset=ix[slot==k]
                    by_rank.append(dict(day=day,term=key,rank=k,n=len(subset)//2,gain=change[subset].sum(),
                             contact=change[subset[y[subset]==3]].sum(),touched=int((y[subset]==3).sum())))
    return rows,by_rank
def run():
    hist=[];result=[];metrics=[];parts=[]
    for day in range(3):
        b,a,z=dataset(day)
        s=current(b,a,z)
        h=forecasts(b)
        hist.append(record(b,a,s,h))
        if not day:continue
        model=fit(hist[:-1]);summary=report(model)
        write(OUT/f'early_model_{day}.json',summary)
        print(day,summary['beta'],summary['calibration'],summary['retained'],summary['groups'][:4],flush=True)
        metrics.extend(evaluate_contact(hist[-1],model,day))
        t=forecasts_for_pairs(b,a,s,h,model)
        print('pairs',len(t['mean']),'means',np.quantile(t['mean'],[0,.25,.5,.75,.9,.95,.99,1]),'sd',np.quantile(t['sd'],[.01,.5,.99]),flush=True)
        rows,details=score(b,s,t,day)
        result.extend(rows);parts.extend(details)
        del b,a,z,s,h,t
    t=pd.DataFrame(result)
    t.to_csv(OUT/'screen_daily.csv',index=False)
    cols=['term','mode']
    r=t.drop(columns='day').groupby(cols).sum().join(t.pivot(index=cols,columns='day',values='gain'))
    r[['gain','contact']]=r[['gain','contact']].div(r.n,axis=0)*1.e6
    r.to_csv(OUT/'screen.csv')
    print(r.round(3).to_string())
    pd.DataFrame(parts).to_csv(OUT/'boundaries.csv',index=False)
    u=pd.DataFrame(metrics);u.to_csv(OUT/'contact.csv',index=False)
    print(u.round(6).to_string(index=False),flush=True)
if __name__=='__main__':run()
