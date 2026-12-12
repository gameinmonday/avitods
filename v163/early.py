"""Probe log-price residuals under V150. Only past-priced days 1 and 2."""
from v163.prior import OUT,logprice,np,pd
from v138.cache import dataset
from v151.context import current,PreparedNDCG
from scipy.optimize import brentq
def factors(b,a,prior):
    log=logprice(a)
    hat,median,reliability=prior.astype(float).T
    valid=(reliability>=.6)&np.isfinite(log)
    residual=np.where(valid,log-hat,np.nan)
    df=pd.DataFrame(dict(res=residual,price=log,title=hat))
    central=df.groupby(b.d.group,sort=False).median()
    rel=df.to_numpy()-np.repeat(central.to_numpy(),b.sizes,axis=0)
    return residual,rel[:,0],rel[:,1],rel[:,2],valid
def one(day):
    assert day in [1,2]
    b,a,z=dataset(day)
    prior=np.load(OUT/'train.npy',mmap_mode='r')[b.d.rows]
    res,local,price,title,ok=factors(b,a,prior)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    s=current(b,a,z)[0]
    idx=np.lexsort((b.d.item,-s,b.d.group))
    ix=idx[np.arange(len(s))-np.repeat(b.starts,b.sizes)<16]
    ids,first,c=np.unique(b.d.group[ix],return_index=True,return_counts=True)
    np.testing.assert_array_equal(ids,m.group_ids)
    y=b.d.y[ix]/np.repeat(np.maximum(m.ideal,1),c)
    def predict(k):
        e=np.exp(k*s[ix])
        return e*np.repeat(np.add.reduceat(y,first)/np.add.reduceat(e,first),c)
    p=predict(brentq(lambda k:(y-predict(k))@s[ix],0,1.5))
    def bins(x):return np.searchsorted([-2,-1.2,-.65,-.25,.25,.65,1.2,2],x[ix])
    def thirds(x):return np.searchsorted([-.35,.35],x[ix])
    f=pd.DataFrame(dict(day=day,y=y,p=p,raw=bins(res),local=bins(local),price=bins(price),title=bins(title),
       discord=10*thirds(price)+thirds(title),cheap=10*thirds(price)+bins(local),known=10*(a[ix,8]>0)+bins(local)))
    return f[ok[ix]]
if __name__=='__main__':
    f=pd.concat([one(1),one(2)],ignore_index=True)
    sums=[]
    for k in f.columns[3:]:
        z=f.groupby(k)[['y','p']].sum()
        z['z']=(z.y-z.p)/np.sqrt(z.p)
        z['log_ratio']=np.log(z.y.where(z.y>0)/z.p.where(z.p>0))
        z=z.join((f.y-f.p).groupby([f[k],f.day]).sum().unstack('day')).reset_index().rename(columns={k:'bin'})
        z['signal']=k
        sums.append(z)
    t=pd.concat(sums)
    t.to_csv(OUT/'early.csv',index=False)
    print(t[(t.signal.isin(['raw','local','title','discord']))|(t.z.abs()>2.)].round(2).to_string(index=False))
