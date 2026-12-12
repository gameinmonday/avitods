"""Estimate which learned statistics still explain normalized actions in V183 on D1–2."""
import json
from v190.retrieval import HEAD,CONFIG,TEMP,OUT as NET,sha
from v186.context import current,dataset,ROOT,np,pd,PreparedNDCG
from scipy.optimize import brentq
OUT=ROOT/'results_v190/probe'
def get(day,until=None,seed=CONFIG['seed']):
    until=until or (5 if day=='test' else min(day,3))
    name=f'net_{seed}_{until}'
    info=json.loads((NET/f'{name}.json').read_text())
    file=TEMP/f'{name}_{day}.npy'
    assert sha(file)==info['predictions'][str(day)] and info['features']==HEAD
    return np.load(file)
def label_moments(b,s,width=16):
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    pos=np.arange(len(s))-np.repeat(b.starts,b.sizes)
    order=np.lexsort((b.d.item,-s,b.d.group))
    ix=order[pos<width]
    size=np.minimum(width,b.sizes)
    start=size.cumsum()-size
    y=b.d.y[ix]/np.repeat(np.maximum(1,m.ideal),size)
    mass=np.add.reduceat(y,start)
    def mean(k):
        v=np.exp(k*s[ix])
        return v*np.repeat(mass/np.add.reduceat(v,start),size)
    v=brentq(lambda k:(y-mean(k))@s[ix],.03,1.8)
    return ix,start,size,y,mean(v),v
def one(day):
    assert day in (1,2)
    b,a,z=dataset(day)
    base=current(b,a,z)[0]
    f=get(day)
    ix,start,size,y,mu,t=label_moments(b,base)
    seen=a[ix,8]>0
    data=[]
    for j,key in enumerate(HEAD):
        values=f[ix,j].astype(float)
        # Within-slate centering for each feature separately.
        x=values-np.repeat(np.add.reduceat(values,start)/size,size)
        for group,mask in [('all',np.ones(len(ix),bool)),('seen',seen),('new',~seen)]:
            v=x*mask
            d=np.add.reduceat((y-mu)*v,start)
            reg=np.sum(mu*v**2)
            data.append(dict(day=day,name=key,subset=group,slope=t,score=d.sum(),variance=d@d,mass=reg))
    return data
if __name__=='__main__':
    t=pd.DataFrame([row for day in (1,2) for row in one(day)])
    OUT.mkdir(exist_ok=True,parents=True)
    t.to_csv(OUT/'moments.csv',index=False)
    g=t.groupby(['name','subset'])
    info=g[['score','variance','mass']].sum()
    info['z']=info.score/np.sqrt(info.variance)
    info['scale']=info.score/(info.mass*g.slope.mean())
    info=info.join(t.pivot(index=['name','subset'],columns='day',values='score'))
    print(info.sort_values('z',key=abs,ascending=False).head(18).round(3).to_string())
