"""Paired NDCG, direct action components and the predeclared transfer checks."""
import json
from v105.history import np,pd,write
from v125.boost import OUT,NAMES
from v27.uncertainty import ci
from v79.stress import original

def analyse():
    df=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    assert len(df)==31292 and df.query_index.is_unique
    groups=original().set_index('query_index').loc[df.query_index]
    np.testing.assert_array_equal(groups.day,df.day)
    df['component']=groups.component.to_numpy()
    direct=pd.DataFrame([row for i in range(5) for row in json.loads((OUT/f'direct_{i}.json').read_text())])
    direct.to_csv(OUT/'direct_days.csv',index=False)
    tab=direct.drop(columns=['day','delta']).groupby(['model','ref']).sum()
    tab['delta']=(tab.contact_gain+tab.click_gain)/tab.n
    tab['direct_contacts']=tab.contact_gain/tab.n
    tab['direct_clicks']=tab.click_gain/tab.n
    tab.to_csv(OUT/'direct.csv')
    rows=[]
    gate={}
    stats=json.loads((OUT/'against_v109.json').read_text())
    for k in NAMES:
        np.testing.assert_array_equal(df.loc[df.day<2,k],df.loc[df.day<2,'v109'])
        np.testing.assert_allclose(tab.loc[(k,'v109'),'delta'],(df[k]-df.v109).mean(),rtol=0,atol=1e-14)
        for label,q in [*df.groupby('day'),('all',df),('D2-4',df[df.day>=2]),('late',df[df.day>=3]),('contacts',df[df.n_contacts>0])]:
            cluster=pd.MultiIndex.from_frame(q[['day','component']])
            delta=q[k].to_numpy()-q.v109.to_numpy()
            c=ci(delta,np.ones(len(q)),cluster)
            rows.append(dict(model=k,period=label,n=len(q),ndcg=q[k].mean(),v109=q.v109.mean(),delta=c['mean'],
                             low95=c['ci95'][0],high95=c['ci95'][1],weighted_delta=np.average(delta,weights=np.clip(q.pooled_odds,.2,5.)),
                             wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
        s=stats[k]
        tests={f'day{i}':s['days'][str(i)]['vs_v109']['mean']>1e-14 for i in (2,3,4)}
        tests['folds']=s['fold_wins']>=3
        for p in ('late','all'):
            tests[p]=s[p]['vs_v109']['mean']>1e-14
            tests[p+'_shifted']=s[p]['weighted_vs_v109']['mean']>1e-14
        gate[k]=dict(checks=tests,pass_initial=all(tests.values()))
    pd.DataFrame(rows).to_csv(OUT/'matched.csv',index=False)
    write(OUT/'gate.json',gate)
    print(tab.to_string())
    print(gate)

if __name__=='__main__':analyse()
