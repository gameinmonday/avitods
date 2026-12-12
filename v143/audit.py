"""Matched direct effects against V109 and V142 purpose, with temporal fixtures."""
from types import SimpleNamespace
from unittest.mock import patch
import json
import pandas as pd
from v143.focus import changes,NAMES,OUT,np,write,ROOT
from v142.trial import OUT as OTHER
from v20 import recent
from v27.uncertainty import ci


def fixture(seconds,query=(1,1,1),view=False,bad=False):
    n=len(seconds)
    item=np.array([[1,2,3,4],[1,2,5,6],[1,2,7,8]])[:n].ravel()
    group=np.repeat(np.arange(n),4)
    b=SimpleNamespace(d=SimpleNamespace(name='test',group=group,rows=np.arange(len(group))),
                      sizes=np.full(n,4),starts=np.arange(n)*4)
    a=np.zeros((len(group),16))
    a[:,2]=np.repeat(np.asarray(seconds)/86400,4);a[:,7]=10;a[:,9]=9;a[:,11]=.9
    if n>1:
        a[7,9]=0;a[7,11]=0
        if view:a[0,8]=a[4,8]=1
        if bad:a[5,2]=a[1,2]
    with patch.object(recent,'keys',return_value=item),patch.object(recent.np,'load',return_value=np.zeros(len(group))):
        return changes(b,a,queries=np.asarray(query)[:n],item=item)


def check():
    d=fixture([0,100])
    assert (d['focused'][4:6]<0).all() and not d['loyalty'].any()
    assert fixture([0,100],query=[1,2])['loyalty'][7]<0
    assert not fixture([0,100],view=True)['intent'][4]
    assert not fixture([0,100],bad=True)['intent'].any()
    assert not fixture([0,0])['intent'].any()
    assert not fixture([0,1900])['intent'].any()
    extended=fixture([0,100,150])
    for k in NAMES: np.testing.assert_array_equal(d[k],extended[k][:8])


def audit():
    check()
    def load(path,name):
        return pd.read_csv(path/name,float_precision='round_trip')
    ids=['day','query_index','v109']
    df=load(OUT,'per_query.csv.gz').merge(load(OTHER,'per_query.csv.gz')[ids+['purpose']],on=ids,validate='1:1')
    cluster=pd.read_csv(ROOT/'results_v21/audit/clusters.csv.gz',usecols=['day','query_index','component'])
    df=df.merge(cluster,on=ids[:2],validate='1:1')
    assert len(df)==31292
    baseline=load(OTHER,'actions.csv')
    actions=pd.concat([load(OUT,'actions.csv'),baseline[baseline.name=='purpose']])
    result=[]
    for label,q in [(f'D{i}',df[df.day==i]) for i in range(5)]+[('early',df[df.day<3]),('late',df[df.day>=3]),('all',df)]:
        a=actions[actions.day.isin(q.day.unique())].drop(columns='day').groupby('name').sum()
        assert (a.n==len(q)).all()
        clusters=pd.MultiIndex.from_frame(q[['day','component']])
        for k in NAMES:
            for ref in ['v109','purpose']:
                diff=(q[k]-q[ref]).to_numpy()
                s=ci(diff,np.ones(len(q)),clusters)
                impact=a.loc[k]-a.loc[ref]
                oc=impact.weighted_opens/len(q);ct=impact.weighted_contacts/len(q)
                np.testing.assert_allclose(oc+ct,diff.mean(),rtol=0,atol=2e-15)
                result.append(dict(period=label,model=k,ref=ref,n=len(q),ndcg=q[k].mean(),base=q[ref].mean(),
                    delta=s['mean'],low=s['ci95'][0],high=s['ci95'][1],
                    weighted=np.average(diff,weights=q.pooled_odds.to_numpy().clip(.2,5.)),
                    opens=oc,contacts=ct,open_slots=int(impact.open_slots),contact_slots=int(impact.contact_slots),
                    better=int((diff>1e-14).sum()),worse=int((diff< -1e-14).sum())))
    table=pd.DataFrame(result)
    table.to_csv(OUT/'paired.csv',index=False)
    print(table[(table.model=='intent')|(table.period=='all')].to_string(index=False,float_format='%.8f'.__mod__))
    test=json.loads((OUT/'coverage_test.json').read_text())
    print({k:dict(rows=sum(d[k]['rows'] for d in test.values()),queries=sum(d[k]['queries'] for d in test.values())) for k in NAMES})


if __name__=='__main__':audit()
