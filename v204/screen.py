"""D0–2 diagnostics before fixing any D3–4 candidates."""
from v204.early import dataset,diag,validate,prediction,proxy,pd,np,OUT
from v204.rules import plans,masks
from v200.evaluate import observe,PreparedNDCG
from v198.slate import rerank

def day(d):
    assert d<=2
    b,a,z=dataset(d)
    s=prediction(b,a,z)
    ix,effect=diag(b,a,s)
    unseen=a[:,8]==0
    m=masks(proxy(b))
    residuals=[dict(day=d,term=k,**effect((v&unseen)[ix])) for k,v in m.items()]
    metric=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=metric.ideal>0
    def score(scores):return observe(b,metric,ok,scores)
    base=score(s)
    rows=[]
    for k,v in plans(m,unseen).items():
        for fixed,y in [('open',score(s+v)),('locked',score(rerank(b,s,v)))]:
            q=y-base
            rows.append(dict(day=d,term=k,mode=fixed,n=len(q),delta=q[:,0].sum(),contact=q[:,1].sum(),
                             wins=(q[:,0]>1.e-14).sum(),losses=(q[:,0]<-1.e-14).sum()))
    print('D',d,flush=True)
    return rows,residuals
if __name__=='__main__':
    validate();t=[];r=[]
    for d in range(3):
        scores,effects=day(d)
        t.extend(scores);r.extend(effects)
    df=pd.DataFrame(t)
    keys=['term','mode']
    df.to_csv(OUT/'screen_daily.csv',index=False)
    ag=df.drop(columns='day').groupby(keys).sum().join(df.pivot(index=keys,columns='day',values='delta'))
    for col in ['delta','contact']:ag[col]=ag[col]/ag.n*1.e6
    ag.to_csv(OUT/'screen.csv')
    print(ag.round(2))
    df=pd.DataFrame(r)
    df.to_csv(OUT/'segments_daily.csv',index=False)
    ag=df.drop(columns='day').groupby('term').sum().join(df.pivot(index='term',columns='day',values='delta'))
    ag['z']=ag.delta/np.sqrt(ag.qvar)
    ag.to_csv(OUT/'segments.csv')
    print(ag.round(2).to_string())
