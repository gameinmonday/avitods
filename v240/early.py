"""Compare softmax calibration and local pair gradients on early dates only."""
from scipy.optimize import brentq
from v233.base import ROOT,dataset,current,np,pd,PreparedNDCG
from v240.features import fields,diagnostics,read
OUT=ROOT/'results_v240/early'
def diagnostic(b,s,depth=10):
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    rank=np.arange(len(s))-np.repeat(b.starts,b.sizes)
    order=np.lexsort((b.d.item,-s,b.d.group))
    ix=order[(rank<depth)&np.repeat(m.ideal>0,b.sizes)]
    _,start,n=np.unique(b.d.group[ix],return_index=True,return_counts=True)
    y=b.d.y[ix]/np.repeat(m.ideal[m.ideal>0],n)
    c=np.where(b.d.y[ix]==3,y,0.)
    score=s[ix]
    def mean(k,t):
        e=np.exp(k*score)
        return e*np.repeat(np.add.reduceat(t,start)/np.add.reduceat(e,start),n)
    def fitted(u):
        k=brentq(lambda z:(u-mean(z,u))@score,.005,2.)
        return mean(k,u)
    mu=fitted(y);mc=fitted(c)
    loc=rank[(rank<depth)&np.repeat(m.ideal>0,b.sizes)]
    # Direction of true NDCG gains from near ties, keeping membership fixed.
    src=np.flatnonzero((loc[1:]!=0)&(loc[1:]<10)&(score[:-1]-score[1:]<=.12))
    w=1./np.log2(loc+2.)
    wdiff=w[src]-w[src+1]
    value=(y[src]-y[src+1])*wdiff
    contact=(c[src]-c[src+1])*wdiff
    def describe(mask,v):
        x=v.astype(float)
        d=x*mask
        r=np.add.reduceat(d*(y-mu),start)
        rc=np.add.reduceat(d*(c-mc),start)
        dv=d[src]-d[src+1]
        a=value*dv
        return dict(n=int(mask.sum()),nonzero=np.count_nonzero(d),actual=d@y,expected=d@mu,gain=r.sum(),variance=r@r,
                contact=rc.sum(),near=a.sum(),near_var=a@a,near_contact=contact@dv)
    return ix,describe
def one(day):
    assert day in (0,1,2)
    b,a,z=dataset(day)
    s=current(b,a,z)
    ix,describe=diagnostic(b,s)
    v=fields(b,a,read(str(day)))
    v={k:t[ix] for k,t in v.items()}
    rows=[]
    for group,kind,mask,values in diagnostics(v):
        for name,value in values.items():
            rows.append(dict(day=day,group=group,kind=kind,key=name,**describe(mask,value)))
    print('done',day,flush=True)
    return rows
def aggregate(frame):
    keys=['group','kind','key']
    summary=frame.drop(columns='day').groupby(keys).sum()
    summary['z']=summary.gain/np.sqrt(summary.variance)
    summary['local_z']=summary.near/np.sqrt(summary.near_var)
    for name in ['gain','near']:
        summary=summary.join(frame.pivot(index=keys,columns='day',values=name).add_prefix(name+'_'))
    return summary
if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    t=pd.DataFrame([row for day in range(3) for row in one(day)])
    t.to_csv(OUT/'daily.csv',index=False)
    summary=aggregate(t)
    summary.to_csv(OUT/'summary.csv')
    z=summary.query('nonzero>=1000').copy()
    z['agree']=np.where(z.z*z.local_z>0,np.sqrt(abs(z.z*z.local_z)),0)
    print(z.sort_values('agree',ascending=False).head(20)[['nonzero','gain','contact','z','local_z','gain_0','gain_1','gain_2','near_0','near_1','near_2']].round(3).to_string())
