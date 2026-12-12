"""Paired audit of V204 candidates against the exact V201 rankings."""
from v186.context import ROOT,np,pd,original,ci
from v201.sequence import OUT as BASE
from v200.evaluate import full,source,observe,compare

def against(out,names):
    t=pd.read_csv(out/'per_query.csv.gz',float_precision='round_trip')
    ref=pd.read_csv(BASE/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    t['v201']=ref.loc[t.query_index,'follow'].to_numpy()
    t['component']=original().set_index('query_index').loc[t.query_index,'component'].to_numpy()
    rows=[]
    for d,f in [*t.groupby('day'),('all',t),('early',t[t.day<3]),('late',t[t.day>=3]),('contacts',t[t.n_contacts>0]),*[(f'd3_{i}',v) for i,v in t[t.day==3].groupby('fold')]]:
        groups=pd.MultiIndex.from_frame(f[['day','component']])
        for k in names:
            delta=(f[k]-f.v201).to_numpy()
            c=ci(delta,np.ones(len(f)),groups)
            rows.append(dict(period=str(d),model=k,n=len(f),candidate=f[k].mean(),v201=f.v201.mean(),delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],
                        weighted_delta=np.average(delta,weights=f.pooled_odds.clip(.2,5.)),wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    table=pd.DataFrame(rows)
    act=pd.read_csv(out/'actions.csv')
    base=pd.read_csv(BASE/'actions.csv')
    base=base[base.name=='follow'].set_index('day')
    act=act[act.name.isin(names)].copy()
    for col in ['weighted_opens','weighted_contacts','open_slots','contact_slots']:
        act[col]-=act.day.map(base[col])
    act.to_csv(out/'actions_vs_v201.csv',index=False)
    for k in names:
        subset=act[act.name==k]
        for period,values in [*subset.groupby('day'),('all',subset),('early',subset[subset.day<3]),('late',subset[subset.day>=3])]:
            loc=(table.model==k)&(table.period==str(period))
            assert values.n.sum()==table.loc[loc,'n'].item()
            for col in ['contacts','opens']:
                table.loc[loc,col+'_delta']=values['weighted_'+col].sum()/values.n.sum()
            assert abs((table.contacts_delta+table.opens_delta-table.delta)[loc].item())<2e-14
        r=table[table.model==k].set_index('period')
        print(k,'vs V201 x 1e6',r.delta.mul(1e6).round(1).to_dict(),'weighted all/late',r.loc[['all','late'],'weighted_delta'].mul(1e6).round(1).tolist(),
              'contacts all/late',r.loc[['all','late'],'contacts_delta'].mul(1e6).round(1).tolist(),flush=True)
    table.to_csv(out/'vs_v201.csv',index=False)

def cold(out,fn):
    full(out,fn)
    b,a,base,m,ok,meta=source('gap')
    values=fn(b,a,base)
    anchor=observe(b,m,ok,values.pop('v201'))
    expected=pd.read_csv(BASE.parent/'gap/full.csv').set_index('model').loc['follow','ndcg']
    assert abs(anchor[:,0].mean()-expected)<1e-14
    rows=[compare(k,anchor,observe(b,m,ok,s),meta.component.to_numpy()) for k,s in values.items()]
    df=pd.DataFrame(rows).rename(columns={'v183':'v201'})
    df.to_csv(out.parent/'gap/vs_v201.csv',index=False)
    print('D0->4 vs V201\n',df.round(7).to_string(index=False),flush=True)
