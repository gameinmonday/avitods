"""V150 OOF prediction with per-query checks. Compare new scores by query and contact."""
from v149.reference import parent,trial,write,digest,np,pd,ROOT,PreparedNDCG,original,ci
from v150.intent import OUT as BASE,OPAQUE,RENTAL,offsets
def current(b,a,z):
    v146,role,code=parent(b,a,z)
    x,offers,asks=[np.load(p,mmap_mode='r')[b.d.rows] for p in [OPAQUE/'train.npy',RENTAL/'offers.npy',RENTAL/'asks.npy']]
    v150=v146+offsets(b,a,x,offers,asks)['both']
    ref=pd.read_csv(BASE/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    valid=m.ideal>0
    np.testing.assert_array_equal(ref.loc[m.group_ids[valid],'both'],m.per_query(v150)[valid])
    return v150,role,code,x
def against(out,names):
    a=pd.read_csv(out/'per_query.csv.gz',float_precision='round_trip')
    ref=pd.read_csv(BASE/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    a['v150']=ref.loc[a.query_index,'both'].to_numpy()
    a['component']=original().set_index('query_index').loc[a.query_index,'component'].to_numpy()
    rows=[]
    for d,f in [*a.groupby('day'),('all',a),('early',a[a.day<3]),('late',a[a.day>=3]),('contacts',a[a.n_contacts>0]),*[(f'd3_{i}',v) for i,v in a[a.day==3].groupby('fold')]]:
        groups=pd.MultiIndex.from_frame(f[['day','component']])
        for k in names:
            delta=(f[k]-f.v150).to_numpy()
            c=ci(delta,np.ones(len(f)),groups)
            rows.append(dict(period=str(d),model=k,n=len(f),candidate=f[k].mean(),v150=f.v150.mean(),delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],
                        weighted_delta=np.average(delta,weights=f.pooled_odds.clip(.2,5.)),wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    table=pd.DataFrame(rows)
    table.to_csv(out/'vs_v150.csv',index=False)
    act=pd.read_csv(out/'actions.csv')
    base=pd.read_csv(BASE/'actions.csv')
    base=base[base.name=='both'].set_index('day')
    act=act[act.name.isin(names)].copy()
    for col in ['weighted_opens','weighted_contacts','open_slots','contact_slots']:
        act[col]-=act.day.map(base[col])
    act.to_csv(out/'actions_vs_v150.csv',index=False)
    for k in names:
        t=table[table.model==k].set_index('period')
        print(k,'vs V150 x 1e6',t.delta.mul(1e6).round(1).to_dict(),'weighted all/late',t.loc[['all','late'],'weighted_delta'].mul(1e6).round(1).tolist())
    print(act.drop(columns='day').groupby('name').sum().to_string())
