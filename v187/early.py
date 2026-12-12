"""V183 normalized gain residuals on D0 through D2 only."""
from v187.units import OUT,encode,flags,pd,np
from v186.context import dataset,current,PreparedNDCG
from scipy.optimize import brentq

def one(day,codes):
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
    for k,d in flags(b,a,codes[b.d.rows]):
        for label,mask in [('all',d['clean']),('extended',d['extended'])]:
            for size in ['pair','multi']:
                group=mask&(d['large']==(size=='multi'))
                for feature,choice in [('same',d['common']),('above',d['pricy']),('cheapest',~d['pricy']&~d['common'])]:
                    take=(group&choice)[ix]
                    rows.append(dict(day=day,method=k,coverage=label,size=size,feature=feature,n=int(take.sum()),
                                     actual=y[take].sum(),pred=mu[take].sum()))
    print('checked day',day,flush=True)
    return rows
if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    train=encode([0,1,2])
    t=pd.DataFrame([r for day in range(3) for r in one(day,train)])
    t.to_csv(OUT/'early.csv',index=False)
    keys=['method','coverage','size','feature']
    s=t.groupby(keys)[['actual','pred','n']].sum()
    s['z']=(s.actual-s.pred)/np.sqrt(s.pred)
    s=s.join(t.assign(diff=t.actual-t.pred).pivot(index=keys,columns='day',values='diff'))
    print(s.round(3).to_string())
