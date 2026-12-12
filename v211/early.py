"""D0–2 diagnostic only. No target fitting for the deployed offsets."""
from scipy.optimize import brentq
from v211.context import baseline,active,summaries,history,V207,verify,rerank,np,pd,ROOT,dataset,PreparedNDCG
OUT=ROOT/'results_v211/early'
def attributes(d):
    def maxq(x):return np.maximum.reduceat(x,d.starts)[d.q]
    def sumq(x):return np.add.reduceat(x,d.starts)[d.q]
    everyone=maxq(d.views==0)==0
    rising=(d.views==maxq(d.views))&(d.views>0)
    hot=(d.age== -maxq(-d.age))&(d.views>0)
    attrs=dict(single=d.n==1,small=d.n<=3,minority=d.exposure<.5,dominant=d.exposure>.5,largest=d.n==maxq(d.n),
        unseen=d.views==0,observed=d.views>0,repeat=d.views>=2,favorite=rising,recent=hot,
        only_history=(d.views>0)&~everyone,present_all=rising&everyone,stale=(d.views>0)&~hot,
        concentrated=d.share>=.5,seen=d.seen>0,missing=(d.views>0)&(d.seen==0),fresh=(d.views>0)&(d.last>d.age),
        prior=(d.views+1)/(sumq(d.views+1))>d.exposure,under=(d.views+1)/(sumq(d.views+1))>d.ctr/sumq(d.ctr),
        weak=(d.views>0)&(d.n<=3),minor_views=(d.views>0)&(d.exposure<.5),
        expected=rising&(d.exposure>.5),surprise=rising&(d.exposure<.5),popular=d.best==maxq(d.best),
        majority_ctr=d.ctr/sumq(d.ctr)>.5,modal_ctr=(d.ctr/d.n)==maxq(d.ctr/d.n),
        price=d.budget>0)
    log=np.log
    cont=dict(n=log(d.n),effectivesize=-log(d.concentration),pctr=log(d.ctr),mean_ctr=log(d.ctr/d.n),
        strongest=log(d.best),relative_ctr=log(d.best/d.ctr),log_views=np.log1p(d.views),share=d.share,
        fresh=-np.log1p(d.age),seen=np.log1p(d.seen),outside=np.log1p(d.his),
        views_per_offer=log((1+d.views)/d.n),views_over_rate=log((1+d.views)/d.ctr),
        external_per_offer=log((1+d.his)/d.n),view_strength=d.views/(d.views+3),
        personal_surplus=d.views/(d.views+3)-d.exposure,
        share_surplus=d.share-d.exposure,history_distance=d.views/sumq(d.views)-d.ctr/sumq(d.ctr))
    return attrs,cont

def diag(day):
    assert day in (0,1,2)
    b,a,z=dataset(day)
    s0,s=baseline(b,a,z)
    residual=history(b,a,day)
    verify(b,rerank(b,s0,residual),V207,'history')
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    block,ix,small=active(b,a)
    assert np.all(np.abs(residual[~np.repeat(block,b.sizes)])<1.e-12)
    d=summaries(small,a[ix])
    flags,cont=attributes(d)
    row=np.full(len(a),-1)
    row[ix]=np.arange(len(ix))
    position=np.arange(len(s))-np.repeat(b.starts,b.sizes)
    order=np.lexsort((b.d.item,-s,b.d.group))
    ok=np.repeat(m.ideal>0,b.sizes)
    ideal=np.repeat(m.ideal,b.sizes)
    rows=[]
    for mode,mask in [('ten',position<10),('inner',(position<10)&(position>0)),('all',position>=0)]:
        use=order[mask&ok]
        first,n=np.unique(b.d.group[use],return_index=True,return_counts=True)[1:]
        y=b.d.y[use]/ideal[use]
        c=np.where(b.d.y[use]==3,y,0.)
        scores=s[use]
        def p(k):
            e=np.exp(k*scores)
            return e/np.repeat(np.add.reduceat(e,first),n)
        def mean(k,t):return p(k)*np.repeat(np.add.reduceat(t,first),n)
        scale=brentq(lambda k:(y-mean(k,y))@scores,.01,2.)
        mu=mean(scale,y)
        mc=mean(brentq(lambda k:(c-mean(k,c))@scores,.01,2.),c)
        keep=row[use]>=0
        q,first,n=np.unique(b.d.group[use[keep]],return_index=True,return_counts=True)
        pos=use[keep]
        gid=d.code[row[pos]]
        w=residual[pos]
        y,mu,c,mc=y[keep],mu[keep],c[keep],mc[keep]
        def center(v):return v-np.repeat(np.add.reduceat(v,first)/n,n)
        wc=center(w)
        def estimate(kind,name,v):
            x=v.astype(float)
            g=np.add.reduceat((y-mu)*x,first)
            direct=np.add.reduceat((c-mc)*x,first)
            xd=center(x)
            alignment=wc@xd/np.sqrt((wc@wc)*(xd@xd)) if (wc@wc)*(xd@xd)>0 else None
            rows.append(dict(day=day,mode=mode,kind=kind,key=name,rows=len(x),groups=len(q),slope=scale,nonzero=np.count_nonzero(x),
                actual=y@x,expected=mu@x,gain=g.sum(),var=g@g,contacts=direct.sum(),correlation=alignment))
        for k,v in flags.items():estimate('flag',k,v[gid])
        for k,v in cont.items():estimate('continuous',k,v[gid])
        if day:
            estimate('model','V207',w)
            estimate('model','promoted',w>1.e-8)
    print(day,'mixed',block.sum(),'eligible',((m.ideal>0)&block).sum(),'rows',len(ix),flush=True)
    return rows
if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    data=pd.DataFrame([r for day in range(3) for r in diag(day)])
    data.to_csv(OUT/'daily.csv',index=False)
    keys=['mode','kind','key']
    summary=data.groupby(keys)[['nonzero','actual','expected','gain','var','contacts']].sum()
    summary['z']=summary.gain/np.sqrt(summary['var'])
    summary['corr_v207']=data.groupby(keys).correlation.mean()
    summary=summary.join(data.pivot(index=keys,columns='day',values='gain'))
    summary.to_csv(OUT/'summary.csv')
    print(summary.loc['ten'][['gain','z','corr_v207','contacts',0,1,2]].sort_values('z').round(3).to_string())
