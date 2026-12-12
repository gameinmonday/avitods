"""Paired inference against the exact V201 order. No scoring function sees labels."""
from v201.sequence import continuous,signals,codes,current,check
from v186.context import original,ci,np,pd,ROOT,PreparedNDCG,trial,write,digest
from v200.evaluate import source,compare,observe
from v198.slate import rerank
from v180.context import verify
ANCHOR=ROOT/'results_v201/sequence'
def reference(b,a,base):
    return continuous(b,base,signals(b,a,codes()[b.d.rows]))
def anchor(b,a,z):
    result=reference(b,a,current(b,a,z)[0])
    verify(b,result,ANCHOR,'follow')
    return result
def paired(folder,names):
    t=pd.read_csv(folder/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    r=pd.read_csv(ANCHOR/'per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[t.index]
    assert (t.day==r.day).all()
    t['ref']=r.follow
    t['component']=original().set_index('query_index').loc[t.index,'component']
    rows=[]
    for d,f in [*t.groupby('day'),('all',t),('early',t[t.day<3]),('late',t[t.day>=3]),('active',t[t.day>0]),('contacts',t[t.n_contacts>0]),*[(f'd3_{i}',s) for i,s in t[t.day==3].groupby('fold')]]:
        groups=pd.MultiIndex.from_frame(f[['day','component']])
        for k in names:
            delta=(f[k]-f.ref).to_numpy()
            c=ci(delta,np.ones(len(f)),groups)
            rows.append(dict(period=str(d),model=k,n=len(f),candidate=f[k].mean(),v201=f.ref.mean(),delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],weighted_delta=np.average(delta,weights=f.pooled_odds.clip(.2,5.)),wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    table=pd.DataFrame(rows)
    table.to_csv(folder/'vs_v201.csv',index=False)
    act=pd.read_csv(folder/'actions.csv')
    base=pd.read_csv(ANCHOR/'actions.csv')
    base=base[base.name=='follow'].set_index('day')
    act=act[act.name.isin(names)].copy()
    for col in ['weighted_opens','weighted_contacts','open_slots','contact_slots']:
        act[col]-=act.day.map(base[col])
    act.to_csv(folder/'actions_vs_v201.csv',index=False)
    print(table.pivot(index='model',columns='period',values='delta')[['0','1','2','3','4','all','late']].mul(1.e6).round(1),flush=True)
def cold(folder,fn):
    b,a,base,m,ok,meta=source('gap')
    ref=reference(b,a,base)
    assert abs(m.mean(ref)-pd.read_csv(ANCHOR.parent/'gap/full.csv').set_index('model').loc['follow','ndcg'])<1.e-14
    v=observe(b,m,ok,ref)
    rows=[]
    for k,s in fn(b,a,ref).items():
        x=observe(b,m,ok,s)
        np.testing.assert_allclose(x[:,0],m.per_query(s)[ok],rtol=0,atol=2.e-15)
        rows.append(compare(k,v,x,meta.component.to_numpy()))
    report=pd.DataFrame(rows).rename(columns={'v183':'v201'})
    report.to_csv(folder/'gap.csv',index=False)
    print(report[['model','ndcg','delta','low95','high95','contact_delta']].round(6),flush=True)
def zscore(b,x):
    x=x.astype(float)
    repeat=lambda r:np.repeat(r,b.sizes)
    center=x-repeat(np.add.reduceat(x,b.starts)/b.sizes)
    return (center/(.05+repeat(np.sqrt(np.add.reduceat(center*center,b.starts)/b.sizes)))).clip(-3.,3.)
