"""Directional diagnostics on only the first three dates, using V81 offsets."""
from v47.posterior import ROOT,frozen,Boundary,PreparedNDCG,np,pd
from v82.protect import changes,baseline
from v19.bench import array
from scipy.optimize import brentq
OUT=ROOT/'results_v102/diagnose'
def test(b,a,v):
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    top=np.lexsort((b.d.item,-v,b.d.group))
    ok=(m.ideal>0)&(b.sizes>=10)
    n=np.minimum(16,b.sizes[ok])
    starts=np.cumsum(n)-n
    idx=top[np.repeat(b.starts[ok],n)+np.arange(n.sum())-np.repeat(starts,n)]
    y=b.d.y[idx]/np.repeat(m.ideal[ok],n)
    score=v[idx]
    total=np.add.reduceat(y,starts)
    def residual(t):
        x=np.exp(score*t)
        return y-x*np.repeat(total/np.add.reduceat(x,starts),n)
    r=residual(brentq(lambda t:score@residual(t),-.05,2.))
    x=a[idx]
    p=x[:,1].astype('int64');age=x[:,2]*24
    hv=x[:,9];dt=x[:,12];dp=x[:,14];seen=x[:,8]>0
    shape=array(b,'offer_shape','v2/cache')[idx]
    def bin(x,cuts):return np.where(np.isfinite(x),np.searchsorted(cuts,x),-1)
    same=(x[:,14]==0).astype(int)
    near=np.abs(dp)<.25
    has=(hv>0).astype(int)
    repeat=lambda z:np.repeat(z,n)
    pmean=repeat(np.add.reduceat(x[:,0],starts)/n)
    pressure=(age < dt).astype(int)
    return pd.DataFrame(dict(actual=y,pred=y-r,day=int(b.d.name),
      digits=bin(np.log10(np.maximum(1,p))-shape[:,4],[.1,.5,.85,1.1,1.5,2,2.5,3,4]), round=shape[:,4],
      pricefine=(p%100==0).astype(int)*2+((p%10)==0).astype(int)+4*(p%10==9).astype(int)+8*seen,
      pricebin=bin(x[:,23],[.04,.1,.2,.3,.4,.5,.6,.7,.8,.9,.96]), pcbin=bin(x[:,16],[.1,.25,.5,.7,.8,.9,.96,.995]),
      standardized=bin(x[:,24],[-2,-1.5,-1,-.7,-.3,0,.3,.7,1,1.5,2]),
      user_price=bin(dp,[-2,-1,-.6,-.3,-.1,-1e-4,1e-4,.1,.3,.6,1,2])+20*seen,
      exact=same+2*seen+4*bin(hv,[0,1,2,5,15,50]),last=bin(dt,[6,12,24,48,72,96,120])+10*near+20*seen,
      age=bin(age,[1,3,6,12,24,48,72,120,168,336,720,2160,6480]), counts=bin(x[:,8],[0,1,2,3,4,5]),
      origin=bin(age-dt,[-24,-8,-4,-3,-2,-1,0,1,2,3,4,8,24,48])+20*seen,
      bargain=bin(x[:,23],[.1,.25,.5,.75,.9])+10*bin(x[:,24],[-1.5,-.75,.75,1.5]),
      gap=bin(shape[:,0],[.05,.25,.5,1.,2.,3.,5.,7.,10.]),unique=bin(shape[:,10],[0,.01,.05,.1,.2,.5,1.]),
      crowded=bin(shape[:,11],[0,.05,.15,.25,.5,.9]),priced=bin(p,[0,1,10,50,100,500,1000,5000,10000,50000,100000]),
      pctr=bin(x[:,0],[.001,.03,.07,.1,.2,.3,.5,.7,1]),stack=bin(pmean,[.1,.2,.3,.5])+10*bin(x[:,16],[.25,.5,.75,.95]),
      ))
def main():
    pieces=[]
    for day in range(3):
        b=Boundary(day,labels=True)
        a,base,v40,v=frozen(b)
        z,_=baseline(b,a,base,v)
        w=z+changes(b.d.group,a)[0]['two_days']
        pieces.append(test(b,a,w))
        print(day,len(pieces[-1]),flush=True)
    df=pd.concat(pieces,ignore_index=True)
    res=[]
    for k in df.columns[3:]:
        f=df.groupby([k,'day'])[['actual','pred']].sum().reset_index()
        x=f.groupby(k)[['actual','pred']].sum()
        x['rel']=x.actual/x.pred
        x['gap_sd']=(x.actual-x.pred)/np.sqrt(x.pred)
        y=(f.actual-f.pred)/np.sqrt(f.pred)
        x=x.join(f.assign(z=y).pivot(index=k,columns='day',values='z'))
        x['indicator']=k
        res.append(x.rename_axis('level').reset_index())
    OUT.mkdir(parents=True,exist_ok=True)
    full=pd.concat(res,ignore_index=True).dropna()
    full.to_csv(OUT/'early.csv',index=False)
    print(full.loc[full.pred>10].sort_values('gap_sd',key=abs,ascending=False).round(2).head(24).to_string(index=False))
if __name__=='__main__':main()
