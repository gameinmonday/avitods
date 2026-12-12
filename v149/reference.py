"""Verify the V146 OOF order in every slate and compare ablations using the same held-out labels."""
from v146.baseline import ROOT,anchor,compare,trial,np,pd,json,digest,write,PreparedNDCG,original,ci
BASE=ROOT/'results_v146/calibration'
def parent(b,a,z):
    base,prior,role,code=anchor(b,a,z)
    head=np.repeat(np.logical_or.reduceat(role==1,b.starts),b.sizes)
    valid=head&(role==2)&(a[:,8]==0)
    beta=json.loads((BASE/f'fit_{b.d.name}.json').read_text())['separate']['coefficient']
    v146=base+np.column_stack([valid&(code>=2),valid&(code==1)])@beta
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    q=m.ideal>0
    ref=pd.read_csv(BASE/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    np.testing.assert_array_equal(ref.loc[m.group_ids[q],'separate'],m.per_query(v146)[q])
    return v146,role,code
def against(out,names):
    a=pd.read_csv(out/'per_query.csv.gz',float_precision='round_trip')
    ref=pd.read_csv(BASE/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    a['v146']=ref.loc[a.query_index,'separate'].to_numpy()
    a['component']=original().set_index('query_index').loc[a.query_index,'component'].to_numpy()
    rows=[]
    for d,f in [*a.groupby('day'),('all',a),('early',a[a.day<3]),('late',a[a.day>=3]),('contacts',a[a.n_contacts>0]),*[(f'd3_{i}',v) for i,v in a[a.day==3].groupby('fold')]]:
        groups=pd.MultiIndex.from_frame(f[['day','component']])
        for k in names:
            delta=(f[k]-f.v146).to_numpy()
            c=ci(delta,np.ones(len(f)),groups)
            rows.append(dict(period=str(d),model=k,n=len(f),candidate=f[k].mean(),v146=f.v146.mean(),delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],
                        weighted_delta=np.average(delta,weights=f.pooled_odds.clip(.2,5.)),wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    table=pd.DataFrame(rows)
    table.to_csv(out/'vs_v146.csv',index=False)
    act=pd.read_csv(out/'actions.csv')
    base=pd.read_csv(BASE/'actions.csv')
    base=base[base.name=='separate'].set_index('day')
    act=act[act.name.isin(names)].copy()
    for col in ['weighted_opens','weighted_contacts','open_slots','contact_slots']:
        act[col]-=act.day.map(base[col])
    act.to_csv(out/'actions_vs_v146.csv',index=False)
    for k in names:
        t=table[table.model==k].set_index('period')
        print(k,'vs V146 x 1e6',t.delta.mul(1e6).round(1).to_dict(),'weighted all/late',t.loc[['all','late'],'weighted_delta'].mul(1e6).round(1).tolist())
    print(act.drop(columns='day').groupby('name').sum().to_string())
