"""V142 paired audit for fast V138 trials. Check all 31,292 eligible slates."""
import json
from v138.cache import ROOT,trial,np,pd,digest,write
from v142.trial import ROLE,CODE,text_delta,adjustment
from v79.stress import original
from v27.uncertainty import ci
from evaluate import PreparedNDCG
BASE=ROOT/'results_v142/combined'
def arrays(b):
    return [np.load(folder/'train.npy',mmap_mode='r')[b.d.rows] for folder in [ROLE,CODE]]
def anchor(b,a,z):
    role,code=arrays(b)
    prior=z+adjustment(b,a)
    d=text_delta(b,a,role,code)
    result=prior+d['purpose']
    ref=pd.read_csv(BASE/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    np.testing.assert_array_equal(m.per_query(result)[ok],ref.loc[m.group_ids[ok],'purpose'])
    return result,prior,role,code
def compare(out,names):
    f=pd.read_csv(out/'per_query.csv.gz',float_precision='round_trip')
    q=pd.read_csv(BASE/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    np.testing.assert_array_equal(f.v109,q.loc[f.query_index,'v109'])
    f['v142']=q.loc[f.query_index,'purpose'].to_numpy()
    f['component']=original().set_index('query_index').loc[f.query_index,'component'].to_numpy()
    rows=[]
    for p,x in [*f.groupby('day'),('all',f),('early',f[f.day<3]),('late',f[f.day>=3]),('contacts',f[f.n_contacts>0]),*[(f'd3_{k}',g) for k,g in f[f.day==3].groupby('fold')]]:
        labels=pd.MultiIndex.from_frame(x[['day','component']])
        for k in names:
            diff=(x[k]-x.v142).to_numpy()
            c=ci(diff,np.ones(len(x)),labels)
            w=ci(diff,x.pooled_odds.clip(.2,5.).to_numpy(),labels)
            rows.append(dict(period=str(p),name=k,n=len(x),candidate=x[k].mean(),v142=x.v142.mean(),delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],
                             weighted_delta=w['mean'],wins=int((diff>1e-14).sum()),losses=int((diff< -1e-14).sum())))
    table=pd.DataFrame(rows)
    table.to_csv(out/'vs_v142.csv',index=False)
    for k in names:
        t=table[table.name==k].set_index('period')
        print(k,'vs V142 in millionths',t.delta.mul(1e6).round(1).to_dict(),'weighted all/late',t.loc[['all','late'],'weighted_delta'].mul(1e6).round(1).tolist())
    act=pd.read_csv(out/'actions.csv')
    base=pd.read_csv(BASE/'actions.csv')
    base=base[base.name=='purpose'].set_index('day')
    act=act[act.name.isin(names)].copy()
    for col in ['weighted_opens','weighted_contacts','open_slots','contact_slots']:
        act[col]-=act.day.map(base[col])
    act.to_csv(out/'actions_vs_v142.csv',index=False)
    print(act.drop(columns='day').groupby('name').sum().to_string())
