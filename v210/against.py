"""Common unmasked reference for experiments following V209."""
from v209.combine import anchor,ordered,execute,ALL,PARTS,verify,ROOT,np,pd,original,ci,trial,write,digest
from v203.check import reference,zscore,rerank
from v200.evaluate import source,compare,observe,PreparedNDCG
from v209.combine import middle
ANCHOR=ROOT/'results_v209/combined'
def current(b,a,z):
    s=anchor(b,a,z)
    ranks=execute(b,a,s)['joint']
    pred=ordered(b,s,ranks)
    verify(b,pred,ANCHOR,'joint')
    return pred
def paired(folder,names):
    t=pd.read_csv(folder/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    r=pd.read_csv(ANCHOR/'per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[t.index]
    assert (t.day==r.day).all()
    t['ref']=r.joint
    t['component']=original().set_index('query_index').loc[t.index,'component']
    rows=[]
    for d,f in [*t.groupby('day'),('all',t),('early',t[t.day<3]),('late',t[t.day>=3]),('active',t[t.day>0]),('contacts',t[t.n_contacts>0]),*[(f'd3_{i}',s) for i,s in t[t.day==3].groupby('fold')]]:
        groups=pd.MultiIndex.from_frame(f[['day','component']])
        for k in names:
            delta=(f[k]-f.ref).to_numpy()
            c=ci(delta,np.ones(len(f)),groups)
            rows.append(dict(period=str(d),model=k,n=len(f),candidate=f[k].mean(),v209=f.ref.mean(),delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],weighted_delta=np.average(delta,weights=f.pooled_odds.clip(.2,5.)),wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    table=pd.DataFrame(rows)
    table.to_csv(folder/'vs_v209.csv',index=False)
    act=pd.read_csv(folder/'actions.csv')
    base=pd.read_csv(ANCHOR/'actions.csv')
    base=base[base.name=='joint'].set_index('day')
    act=act[act.name.isin(names)].copy()
    for col in ['weighted_opens','weighted_contacts','open_slots','contact_slots']:
        act[col]-=act.day.map(base[col])
    act.to_csv(folder/'actions_vs_v209.csv',index=False)
    print(table.pivot(index='model',columns='period',values='delta')[['0','1','2','3','4','all','late']].mul(1.e6).round(1),flush=True)
def cold(folder,fn):
    b,a,base,m,ok,meta=source('gap')
    prev=reference(b,a,base)
    s=ordered(b,prev,execute(b,a,prev,True)['joint'])
    assert abs(m.mean(s)-pd.read_csv(ANCHOR/'gap.csv').set_index('model').loc['joint','ndcg'])<1.e-14
    v=observe(b,m,ok,s)
    rows=[]
    for k,x in fn(b,a,s).items():
        y=observe(b,m,ok,x)
        np.testing.assert_allclose(y[:,0],m.per_query(x)[ok],rtol=0,atol=2.e-15)
        rows.append(compare(k,v,y,meta.component.to_numpy()))
    report=pd.DataFrame(rows).rename(columns={'v183':'v209'})
    report.to_csv(folder/'gap.csv',index=False)
    print(report[['model','ndcg','delta','low95','high95','contact_delta']].round(6),flush=True)
