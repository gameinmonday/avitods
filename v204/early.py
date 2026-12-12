"""Measure D0–2 utility residuals for directed competition with co-posting-like titles."""
import json
from scipy.optimize import brentq
from v186.context import current,ROOT,np,pd,dataset,PreparedNDCG
from v201.sequence import continuous,signals,codes,check
from v204.fit import OUT,CACHE,BASIS,digest
def validate():
    meta=json.loads((OUT/'proxy.json').read_text())
    for k,v in meta.items():
        path=CACHE/f'{k}.npy' if k in ('proxy','gap') else ROOT/k
        assert digest(path)==v,k
def proxy(b,gap=False):
    if gap:
        assert b.d.name=='4'
        out=np.load(CACHE/'gap.npy',mmap_mode='r')
    else:
        out=np.load(CACHE/'proxy.npy',mmap_mode='r')[b.d.rows]
    assert out.shape==(len(b.d.rows),4,len(BASIS))
    return out
def anchor(b,a,base):
    return continuous(b,base,signals(b,a,codes()[b.d.rows]))
def prediction(b,a,z):
    value=anchor(b,a,current(b,a,z)[0])
    check(b,value,201,'sequence','follow')
    return value
def diag(b,a,s):
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    rank=np.arange(len(s))-np.repeat(b.starts,b.sizes)
    ix=np.lexsort((b.d.item,-s,b.d.group))[(rank<16)&np.repeat(m.ideal>0,b.sizes)]
    _,first,n=np.unique(b.d.group[ix],return_index=True,return_counts=True)
    y=b.d.y[ix]/np.repeat(m.ideal[m.ideal>0],n)
    c=y*(b.d.y[ix]==3)
    def mean(k,yy):
        e=np.exp(k*s[ix])
        return e*np.repeat(np.add.reduceat(yy,first)/np.add.reduceat(e,first),n)
    mu=mean(brentq(lambda k:(y-mean(k,y))@s[ix],.05,1.5),y)
    mc=mean(brentq(lambda k:(c-mean(k,c))@s[ix],.05,1.5),c)
    def effect(mask):
        resid=np.add.reduceat(mask*(y-mu),first)
        return dict(n=int(mask.sum()),obs=y[mask].sum(),expected=mu[mask].sum(),delta=resid.sum(),
                    qvar=resid@resid,contact=(c-mc)[mask].sum())
    return ix,effect
def day(d):
    assert d<=2
    b,a,z=dataset(d)
    s=prediction(b,a,z)
    ix,effect=diag(b,a,s)
    seen=a[ix,8]>0
    q=proxy(b)[ix]
    rows=[]
    for group,sl in [('first',slice(0,1)),('day',slice(0,2)),('week',slice(2,3)),('month',slice(3,4)),('all',slice(None))]:
        scores=q[:,sl,:].max(axis=1)
        for t in (0.,1.5,2.5):
            active=scores>=round(20*(3+t))
            for j,key in enumerate(BASIS):
                rows.append(dict(day=d,interval=group,threshold=t,kind=key,**effect(active[:,j]&~seen)))
    print('day',d,'checked',len(ix),flush=True)
    return rows
def aggregate(frame):
    keys=['interval','threshold','kind']
    df=frame.drop(columns='day').groupby(keys).sum()
    df['z']=df.delta/np.sqrt(df.qvar)
    df['rel']=df.obs/df.expected
    df=df.join(frame.pivot(index=keys,columns='day',values='delta'))
    return df
if __name__=='__main__':
    validate()
    frame=pd.DataFrame([r for d in range(3) for r in day(d)])
    frame.to_csv(OUT/'daily.csv',index=False)
    df=aggregate(frame)
    df.to_csv(OUT/'early.csv')
    print(df.query('kind=="any"').round(2).to_string())
    print(df[df.expected>12].sort_values('z').iloc[np.r_[0:18,-8:0]].round(2).to_string())
