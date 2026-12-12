"""Continuous V183 scores, checked against every saved per-query result."""
from v180.context import current as before,trial,write,digest,np,pd,ROOT,PreparedNDCG,original,ci,dataset,heads,edge,torch,verify
from v183.duplicate import shifts,WORDS,OUT as BASE
def current(b,a,z):
    prior=before(b,a,z)
    x=np.load(WORDS/'signatures_train.npy',mmap_mode='r')[b.d.rows,0]
    result=prior[0]+shifts(b,a,x)['expensive']
    verify(b,result,BASE,'expensive')
    return (result,*prior[1:])
def against(out,names):
    a=pd.read_csv(out/'per_query.csv.gz',float_precision='round_trip')
    ref=pd.read_csv(BASE/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    a['v183']=ref.loc[a.query_index,'expensive'].to_numpy()
    a['component']=original().set_index('query_index').loc[a.query_index,'component'].to_numpy()
    rows=[]
    for d,f in [*a.groupby('day'),('all',a),('early',a[a.day<3]),('late',a[a.day>=3]),('contacts',a[a.n_contacts>0]),*[(f'd3_{i}',v) for i,v in a[a.day==3].groupby('fold')]]:
        groups=pd.MultiIndex.from_frame(f[['day','component']])
        for k in names:
            delta=(f[k]-f.v183).to_numpy()
            c=ci(delta,np.ones(len(f)),groups)
            rows.append(dict(period=str(d),model=k,n=len(f),candidate=f[k].mean(),v183=f.v183.mean(),delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],
                        weighted_delta=np.average(delta,weights=f.pooled_odds.clip(.2,5.)),wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    table=pd.DataFrame(rows)
    table.to_csv(out/'vs_v183.csv',index=False)
    act=pd.read_csv(out/'actions.csv')
    base=pd.read_csv(BASE/'actions.csv')
    base=base[base.name=='expensive'].set_index('day')
    act=act[act.name.isin(names)].copy()
    for col in ['weighted_opens','weighted_contacts','open_slots','contact_slots']:
        act[col]-=act.day.map(base[col])
    act.to_csv(out/'actions_vs_v183.csv',index=False)
    for k in names:
        t=table[table.model==k].set_index('period')
        print(k,'vs V183 x 1e6',t.delta.mul(1e6).round(1).to_dict(),'weighted all/late',t.loc[['all','late'],'weighted_delta'].mul(1e6).round(1).tolist())
    print(act.drop(columns='day').groupby('name').sum().to_string())
