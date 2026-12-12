"""Observed and expected target / IDCG under the V109 temperature. Use days 0, 1, 2 only."""
from v47.posterior import frozen,Boundary,PreparedNDCG,np,pd
from v114.ablate import decompose
from v118.trajectory import OUT,history
from scipy.optimize import brentq
def one(day):
    b=Boundary(day,labels=True)
    a,base,_,v=frozen(b)
    anchors,p=decompose(b,a,base,v)
    score=anchors['v109']
    info=history(b,a)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=(m.ideal>0)&(b.sizes>=10)
    query=np.flatnonzero(ok)
    top=np.lexsort((b.d.item,-score,b.d.group))
    frames=[]
    for limit in [16,1000]:
        width=np.minimum(limit,b.sizes[ok]);offset=np.cumsum(width)-width
        ix=top[np.repeat(b.starts[ok]-offset,width)+np.arange(width.sum())]
        actual=b.d.y[ix]/np.repeat(m.ideal[ok],width)
        total=np.add.reduceat(actual,offset)
        def expected(t):
            x=np.exp(score[ix]*t)
            return x*np.repeat(total/np.add.reduceat(x,offset),width)
        t=brentq(lambda r:score[ix]@(actual-expected(r)),.01,2.)
        ids=np.repeat(query,width)
        f=pd.DataFrame(dict(actual=actual,pred=expected(t),day=day,size=limit,
                  seen=a[ix,8]>0,state=info['state'][ix],query=ids,penalty=-p['repeated'][ix],
                  phrase=info['match'][ix]*2+info['back'][ix],pc=(a[ix,16]*3.999).astype(int),
                  elapsed=np.searchsorted([20,120,600],info['interval'][ix]),
                  overlap=np.searchsorted([.2,.7,.95],info['share'][ix]),
                  last_overlap=np.searchsorted([.2,.7,.95],info['source_share'][ix])))
        frames.append(f[(f.state>0)&(~f.seen)])
    print('completed',day,flush=True)
    return pd.concat(frames)
def main():
    f=pd.concat([one(i) for i in range(3)],ignore_index=True)
    f['all']=0
    g=[]
    for k in ['all','phrase','pc','elapsed','overlap','last_overlap']:
        cols=['size','state',k]
        a=f.groupby(cols)[['actual','pred']].sum()
        a['multiplier']=a.actual/a.pred
        a['z']=(a.actual-a.pred)/np.sqrt(a.pred)
        a['avg_penalty']=f.groupby(cols).penalty.mean()
        d=f.groupby(cols+['day'])[['actual','pred']].sum()
        a=a.join(((d.actual-d.pred)/np.sqrt(d.pred)).unstack('day')).reset_index().rename(columns={k:'bin'})
        a['indicator']=k
        g.append(a)
    tab=pd.concat(g,ignore_index=True)
    OUT.mkdir(exist_ok=True,parents=True)
    tab.to_csv(OUT/'early.csv',index=False)
    print(tab[(tab.indicator=='all')].round(3).to_string(index=False))
    print(tab[(tab.pred>10)&(tab['size']==16)].sort_values('z',key=abs,ascending=False).round(2).head(20).to_string(index=False))
if __name__=='__main__':main()
