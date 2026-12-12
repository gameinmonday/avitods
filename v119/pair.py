"""Compare two dropout realizations only on the same preselected V67 candidate pairs."""
from itertools import combinations
import json
from unittest.mock import patch
from v105.history import anchor,ROOT,np,pd,run,write
from v109.verify import forecasts,heads,swap,OUT as V109
from v113.train import OUT as V113
from v111 import contacts
from v27.uncertainty import ci
from v79.stress import original

OUT=ROOT/'results_v119/pair'
NAMES=['joint','geometric','strong']
SPEC=dict(primary='joint',anchor='V109 veto',inputs=['V109','V113'],
          rule='Leave every V67 exchange in place unless V109 and V113 both prefer the previous occupant of position ten or assign equal utility to the pair. Keep all V102 residuals.',
          controls='Use the geometric mean of the two utilities, or keep the V109 decision unless the absolute V113 log ratio is more than twice the V109 magnitude. Fixed cutoffs, no fitting.',
          gate='Positive paired gain over V109 on D0-D2 together, D3 (at least three of five parts), D4, D3-D4, all, and the latter two also after weighting. Check direct contacts separately. Require stress and shift before release.')

def compare(g109,g113,b,change):
    assert np.all(g109>0) and np.all(g113>0)
    signed=-np.sign(change)
    def difference(x):return np.add.reduceat(signed*x,b.starts)
    m,n=difference(np.log(g109)),difference(np.log(g113))
    left,right=difference(g109)<=0,difference(g113)<=0
    np.testing.assert_array_equal(m<=0,left)
    np.testing.assert_array_equal(n<=0,right)
    return dict(v109=left,v113=right,joint=left&right,geometric=(m+n)<=0,
                strong=np.where(np.abs(n)>2*np.abs(m),right,left))

def variants(b,a,base,v):
    z,w,w102=anchor(b,a,base,v)
    change=b.v12-swap(b,b.v12,[heads(b).mean(0)],1)
    g109,g113=(forecasts(b,folder).astype(float).prod(1) for folder in (V109,V113))
    decisions=compare(g109,g113,b,change)
    touched=np.logical_or.reduceat(change!=0,b.starts)
    differing=decisions['v109']!=decisions['v113']
    assert np.all(touched[differing])
    counts={}
    models=dict(v102=w102)
    for k,cancel in decisions.items():
        changed=cancel!=decisions['v109']
        assert np.all(differing[changed])
        counts[k]=dict(veto=int((cancel&touched).sum()),changed=int(changed.sum()),
                       newly_cancelled=int((cancel&changed).sum()),restored=int((~cancel&changed).sum()))
        models[k]=w102+np.repeat(cancel,b.sizes)*change
    write(OUT/f'coverage_{b.d.name}.json',dict(n=len(touched),swaps=int(touched.sum()),counts=counts))
    with patch.object(contacts,'OUT',OUT):contacts.decompose(b,models)
    return dict(v67=z,v81=w,**models)

def analyse():
    df=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    assert len(df)==31292 and df.query_index.is_unique
    old=pd.read_csv(V113/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    np.testing.assert_array_equal(df.v113,old.loc[df.query_index,'veto'])
    for u,v in combinations(['v109','v113',*NAMES],2):
        assert (df[u]!=df[v]).any(),(u,v)
    # Compare per-query results to the prior neural veto alternatives.
    previous=['109/combined','110/decide','111/contacts','112/factor','113/aligned','115/expected']
    checks=[]
    for path in previous:
        p=ROOT/f'results_v{path}/per_query.csv.gz'
        if not p.exists():continue
        tab=pd.read_csv(p,float_precision='round_trip').set_index('query_index').loc[df.query_index]
        for name in NAMES:
            count=np.count_nonzero(np.abs(tab.to_numpy()-df[name].to_numpy()[:,None])>1e-14,axis=0)
            i=int(np.argmin(count))
            checks.append(dict(model=name,folder=path,nearest=tab.columns[i],differing=int(count[i])))
            assert count.min()>0,(name,path)
    pd.DataFrame(checks).to_csv(OUT/'distinct.csv',index=False)
    direct=pd.DataFrame([r for i in range(5) for r in json.loads((OUT/f'direct_{i}.json').read_text())])
    table=direct.drop(columns=['day','delta']).groupby(['model','ref']).sum()
    table['delta']=(table.contact_gain+table.click_gain)/table.n
    table['direct_contacts']=table.contact_gain/table.n
    table['direct_clicks']=table.click_gain/table.n
    table.to_csv(OUT/'direct.csv')
    groups=original().set_index('query_index').loc[df.query_index]
    np.testing.assert_array_equal(groups.day,df.day)
    df['component']=groups.component.to_numpy()
    rows=[]
    for k in NAMES:
        np.testing.assert_allclose(table.loc[(k,'v109'),'delta'],(df[k]-df.v109).mean(),rtol=0,atol=1e-14)
        for label,q in [*df.groupby('day'),('all',df),('early',df[df.day<3]),('late',df[df.day>=3]),('contacts',df[df.n_contacts>0])]:
            cluster=pd.MultiIndex.from_frame(q[['day','component']])
            delta=q[k].to_numpy()-q.v109.to_numpy()
            c=ci(delta,np.ones(len(q)),cluster)
            rows.append(dict(model=k,period=label,n=len(q),ndcg=q[k].mean(),v109=q.v109.mean(),delta=c['mean'],
                             low95=c['ci95'][0],high95=c['ci95'][1],weighted_delta=np.average(delta,weights=np.clip(q.pooled_odds,.2,5.)),
                             wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    pd.DataFrame(rows).to_csv(OUT/'matched.csv',index=False)
    print(table.to_string())

if __name__=='__main__':
    run('v119/pair.py',SPEC,variants,OUT,NAMES)
    contacts.against(OUT,NAMES)
    analyse()
