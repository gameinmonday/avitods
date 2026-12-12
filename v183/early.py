"""Measure gain residuals in same-slate families of close titles with a single varying field."""
from v180.context import ROOT,pd,np,dataset,current,PreparedNDCG
from scipy.optimize import brentq
from v41.template import OUT as WORDS
OUT=ROOT/'results_v183/families'
def flags(b,a):
    part='test' if b.d.name=='test' else 'train'
    x=np.load(WORDS/f'signatures_{part}.npy',mmap_mode='r')[b.d.rows]
    data=pd.DataFrame(dict(q=b.d.group,exact=x[:,0],age=a[:,2],price=a[:,1],ctr=a[:,0]))
    out={}
    for j,label in enumerate(['exact','sku','start','end']):
        data['template']=x[:,j]
        g=data.groupby(['q','template'],sort=False)
        valid=(x[:,j]!=0)&(g.exact.transform('nunique').to_numpy()>(0 if not j else 1))
        size=g.price.transform('size').to_numpy()
        best=g.ctr.transform('max').to_numpy()
        fresh=g.age.transform('min').to_numpy()
        low=g.price.transform('min').to_numpy()
        common=g.price.transform('nunique').to_numpy()==1
        out[label]=dict(active=valid&(size>1),triple=valid&(size>=3),best=a[:,0]==best,fresh=a[:,2]==fresh,
                        low=a[:,1]==low,common=common)
    return out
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
    for label,types in flags(b,a).items():
        for f in ['best','fresh','low','common']:
            mask=types['active']&(a[:,8]==0)
            for level in (0,1):
                for large in (0,1):
                    take=(mask&(types[f]==level)&(types['triple']==large))[ix]
                    rows.append(dict(day=day,feature=label+'_'+f,flag=level,many=large,n=int(take.sum()),actual=y[take].sum(),pred=mu[take].sum()))
    return rows
if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    t=pd.DataFrame([r for day in range(3) for r in one(day)])
    t.to_csv(OUT/'early.csv',index=False)
    keys=['feature','flag','many']
    s=t.groupby(keys)[['actual','pred','n']].sum()
    s['z']=(s.actual-s.pred)/np.sqrt(s.pred)
    s=s.join(t.assign(diff=t.actual-t.pred).pivot(index=keys,columns='day',values='diff'))
    print(s[s.pred>12].sort_values('z',key=abs,ascending=False).head(12).round(2))
