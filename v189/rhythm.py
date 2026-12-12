"""Phase coherence with other publication ages within a slate. No absolute clock required."""
from v186.context import ROOT,pd,np,dataset,current,PreparedNDCG
from scipy.optimize import brentq
OUT=ROOT/'results_v189/rhythm'
def rhythm(b,a):
    age=a[:,2].astype(float)-.125
    phi=age*2*np.pi
    def rest(x):
        return (np.repeat(np.add.reduceat(x,b.starts),b.sizes)-x)/np.repeat(np.maximum(b.sizes-1,1),b.sizes)
    c=np.cos(phi);s=np.sin(phi);rc=rest(c);rs=rest(s)
    mag=np.hypot(rc,rs)
    norm=np.maximum(mag,.15)
    return dict(cosine=c,sine=s,typical=(rc*c+rs*s)/norm,phase=(rc*s-rs*c)/norm,
                peak=np.cos(2*phi),offset=np.sin(2*phi),concentration=mag)
def one(day):
    assert day<=2
    b,a,z=dataset(day)
    s=current(b,a,z)[0]
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    rank=np.arange(len(s))-np.repeat(b.starts,b.sizes)
    ix=np.lexsort((b.d.item,-s,b.d.group))[rank<16]
    first,n=np.unique(b.d.group[ix],return_index=True,return_counts=True)[1:]
    y=b.d.y[ix]/np.repeat(np.maximum(1,m.ideal),n)
    mass=np.add.reduceat(y,first)
    def mean(k):
        e=np.exp(k*s[ix])
        return e*np.repeat(mass/np.add.reduceat(e,first),n)
    mu=mean(brentq(lambda k:(y-mean(k))@s[ix],.05,1.5))
    rows=[]
    r=rhythm(b,a)
    take=(a[:,8]==0)&(a[:,15]>=8)
    for key,v in r.items():
        for lo,hi in [(0,2),(2,30),(30,1e6),(2,1e6)]:
            x=np.where(take&(a[:,2]>=lo+.125)&(a[:,2]<hi+.125),v,0)[ix]
            d=np.add.reduceat((y-mu)*x,first)
            den=np.sum(mu*x*x)
            rows.append(dict(day=day,key=key,lo=lo,hi=hi,estimate=d.sum(),var=d@d,mass=den,n=int(np.count_nonzero(x))))
    return rows
if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    t=pd.DataFrame([r for day in range(3) for r in one(day)])
    t.to_csv(OUT/'early.csv',index=False)
    keys=['key','lo','hi']
    f=t.groupby(keys)[['estimate','var','mass','n']].sum()
    f['z']=f.estimate/np.sqrt(f['var'])
    f['slope']=f.estimate/f.mass
    print(f.join(t.pivot(index=keys,columns='day',values='estimate')).sort_values('z',ascending=False,key=abs).head(10).round(3).to_string())
