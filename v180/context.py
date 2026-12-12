"""Give V178 exactly its exported order with the sorted V171 score values in each display."""
from v164.context import current as before,trial,write,digest,np,pd,ROOT,PreparedNDCG,original,ci
from v138.cache import dataset
from v178.edge import OUT as BASE,edge,heads
from v171.contrast import Visit,OUT as V171,torch
OUT=ROOT/'results_v180/cache'
def ordered(b,proposal,target):
    old=np.lexsort((b.d.item,-proposal,b.d.group))
    new=np.lexsort((b.d.item,-target,b.d.group))
    scores=proposal[old].copy()
    same=(b.d.group[old[1:]]==b.d.group[old[:-1]])
    while True:
        tied=np.flatnonzero((scores[1:]>=scores[:-1])&same)
        if not len(tied):break
        scores[tied+1]=np.nextafter(scores[tied],-np.inf)
    result=np.empty_like(scores)
    result[new]=scores
    np.testing.assert_array_equal(np.lexsort((b.d.item,-result,b.d.group)),new)
    return result
def verify(b,s,folder,key):
    table=pd.read_csv(folder/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    valid=m.ideal>0
    np.testing.assert_array_equal(table.loc[m.group_ids[valid],key],m.per_query(s)[valid])
def make():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    v=Visit();meta={}
    for day in range(5):
        b,a,z=dataset(day)
        prior=before(b,a,z)[0]
        raw=v(b,a,z)['specific']
        verify(b,raw,V171,'specific')
        actual=edge(b,a,prior,raw,heads(b))['veto']
        result=ordered(b,raw,actual)
        verify(b,result,BASE,'veto')
        path=OUT/f'{day}.npy'
        np.save(path,result)
        meta[str(day)]=digest(path)
        write(OUT/'manifest.json',meta)
        print(day,meta[str(day)],flush=True)
def current(b,a,z):
    import json
    day=b.d.name
    path=OUT/f'{day}.npy'
    assert json.loads((OUT/'manifest.json').read_text())[day]==digest(path)
    s=np.load(path)
    verify(b,s,BASE,'veto')
    return (s,*before(b,a,z)[1:])
def against(out,names):
    a=pd.read_csv(out/'per_query.csv.gz',float_precision='round_trip')
    ref=pd.read_csv(BASE/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    a['v178']=ref.loc[a.query_index,'veto'].to_numpy()
    a['component']=original().set_index('query_index').loc[a.query_index,'component'].to_numpy()
    rows=[]
    for d,f in [*a.groupby('day'),('all',a),('early',a[a.day<3]),('late',a[a.day>=3]),('contacts',a[a.n_contacts>0]),*[(f'd3_{i}',v) for i,v in a[a.day==3].groupby('fold')]]:
        groups=pd.MultiIndex.from_frame(f[['day','component']])
        for k in names:
            delta=(f[k]-f.v178).to_numpy()
            c=ci(delta,np.ones(len(f)),groups)
            rows.append(dict(period=str(d),model=k,n=len(f),candidate=f[k].mean(),v178=f.v178.mean(),delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],
                        weighted_delta=np.average(delta,weights=f.pooled_odds.clip(.2,5.)),wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    table=pd.DataFrame(rows)
    table.to_csv(out/'vs_v178.csv',index=False)
    act=pd.read_csv(out/'actions.csv')
    base=pd.read_csv(BASE/'actions.csv')
    base=base[base.name=='veto'].set_index('day')
    act=act[act.name.isin(names)].copy()
    for col in ['weighted_opens','weighted_contacts','open_slots','contact_slots']:
        act[col]-=act.day.map(base[col])
    act.to_csv(out/'actions_vs_v178.csv',index=False)
    for k in names:
        t=table[table.model==k].set_index('period')
        print(k,'vs V178 x 1e6',t.delta.mul(1e6).round(1).to_dict(),'weighted all/late',t.loc[['all','late'],'weighted_delta'].mul(1e6).round(1).tolist())
    print(act.drop(columns='day').groupby('name').sum().to_string())
if __name__=='__main__':make()
