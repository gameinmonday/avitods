"""How well does the minimum in a group of short twins represent a realistic alternative?"""
from scipy.optimize import brentq
from v205.coupled import signals,codes,rerank,np,pd,current,ROOT
from v186.context import dataset,PreparedNDCG
OUT=ROOT/'results_v208/early'
def support(b,a,x):
    seen,discount,middle,_=signals(b,a,x)
    # The nonzero V199 corrections require an identical short word sequence and
    # a single word order. Observed peers at the minimum remain eligible witnesses.
    f=pd.DataFrame(dict(g=b.d.group,bag=x[:,1],price=a[:,1],ctr=a[:,0]))
    gr=f.groupby(['g','bag'],sort=False)
    code=gr.ngroup().to_numpy()
    low=a[:,1]==gr.price.transform('min').to_numpy()
    ctr_max=gr.ctr.transform('max').to_numpy()
    best=np.full(code.max()+1,-np.inf)
    np.maximum.at(best,code[low],a[low,0])
    ctr=best[code]
    assert np.isfinite(ctr[middle!=0]).all()
    return seen,discount,middle,code,low,ctr>=a[:,0],ctr==ctr_max
def visible(code,low,order):
    take=low&(order>-10)
    return np.bincount(code[take],minlength=code.max()+1)[code]>0
def one(day):
    assert day in (0,1,2)
    b,a,z=dataset(day)
    base=current(b,a,z)[0]
    x=codes()[b.d.rows]
    seen,discount,middle,code,low,compares,best=support(b,a,x)
    ref=rerank(b,base+seen,discount)
    inside=visible(code,low,ref)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    take=(ref<0)&(ref>-10)
    ix=np.flatnonzero(take)
    starts,n=np.unique(b.d.group[ix],return_index=True,return_counts=True)[1:]
    y=b.d.y[ix]/np.repeat(np.maximum(m.ideal,1.),b.sizes)[ix]
    z=np.add.reduceat(y,starts)
    s=(base+seen+discount)[ix]
    def expected(k):
        w=np.exp(s*k)
        return w*np.repeat(z/np.add.reduceat(w,starts),n)
    slope=brentq(lambda k:(y-expected(k))@s,.01,2.)
    mu=expected(slope)
    rows=[]
    def record(attr,mask):
        for price,sign in [('moderate',1),('high',-1)]:
            use=(mask&(sign*middle>0))[ix]
            q=np.add.reduceat((y-mu)*use,starts)
            rows.append(dict(day=day,trait=attr,price=price,n=int(use.sum()),slope=slope,actual=y[use].sum(),expected=mu[use].sum(),
                             residual=q.sum(),aligned=sign*q.sum(),variance=q@q))
    record('all',np.ones(len(a),bool))
    for k,v in dict(visible=inside,direct=compares,leading=best,both=inside&compares).items():
        record(k,v)
        record('no_'+k,~v)
    return rows
if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    t=pd.DataFrame([row for day in range(3) for row in one(day)])
    t.to_csv(OUT/'daily.csv',index=False)
    x=t.groupby(['trait','price'])[['n','actual','expected','residual','aligned','variance']].sum()
    x['z']=x.residual/np.sqrt(x.variance)
    x=x.join(t.pivot(index=['trait','price'],columns='day',values='residual'))
    x.to_csv(OUT/'summary.csv')
    print(x.round(3).to_string())
