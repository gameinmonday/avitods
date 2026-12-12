"""Paired coverage, direct effects and uncertainty against V109 and the V134 strict filter."""
import json
from v140.preposition import ROOT,OUT,OLD,NAMES,pd,np
from v27.uncertainty import ci


def paired():
    def forecasts(out):
        return pd.read_csv(out/'per_query.csv.gz',float_precision='round_trip')
    def effects(out):
        return pd.read_csv(out/'actions.csv',float_precision='round_trip')
    idx=['day','query_index','v109']
    prior=forecasts(OLD)[idx+['strict']]
    df=forecasts(OUT).merge(prior,on=idx,validate='1:1')
    c=pd.read_csv(ROOT/'results_v21/audit/clusters.csv.gz',usecols=['day','query_index','component'])
    df=df.merge(c,on=idx[:2],validate='1:1')
    assert len(df)==31292
    act=effects(OLD)
    act=pd.concat([effects(OUT),act[act.name=='strict']],ignore_index=True)
    coverage={str(day):json.loads((OUT/f'coverage_{day}.json').read_text()) for day in range(5)}
    results=[]
    for label,q in [(f'D{d}',df[df.day==d]) for d in range(5)]+[('early',df[df.day<3]),('late',df[df.day>=3]),('all',df)]:
        by_model=act[act.day.isin(q.day.unique())].drop(columns=['day']).groupby('name').sum()
        assert (by_model.n==len(q)).all()
        g=pd.MultiIndex.from_frame(q[['day','component']])
        for ref in ['v109','strict']:
            for k in NAMES:
                delta=(q[k]-q[ref]).to_numpy()
                est=ci(delta,np.ones(len(delta)),g)
                diff=by_model.loc[k]-by_model.loc[ref]
                opens,contacts=diff.weighted_opens/len(q),diff.weighted_contacts/len(q)
                np.testing.assert_allclose(opens+contacts,delta.mean(),rtol=0,atol=2e-15)
                results.append(dict(period=label,model=k,reference=ref,n=len(q),ndcg=q[k].mean(),
                    coverage=sum(coverage[str(day)][k]['queries'] for day in q.day.unique()),
                    delta=delta.mean(),low=est['ci95'][0],high=est['ci95'][1],
                    weighted=np.average(delta,weights=q.pooled_odds.to_numpy().clip(.2,5.)),
                    opens=opens,contacts=contacts,open_slots=int(diff.open_slots),contact_slots=int(diff.contact_slots),
                    wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    result=pd.DataFrame(results)
    result.to_csv(OUT/'paired.csv',index=False)
    print(result[(result.reference=='v109')|(result.period=='all')].to_string(index=False,float_format='%.8f'.__mod__))
    test=json.loads((OUT/'coverage_test.json').read_text())
    for k in NAMES:
        print(k,{key:sum(day[k][key] for day in test.values()) for key in ('rows','queries')})


if __name__=='__main__':
    paired()
