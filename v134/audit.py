"""Paired cluster intervals, action accounting, and scope of the frozen grammar test."""
import json
from v134.grammar import OUT, ROOT, NAMES, np, pd
from v27.uncertainty import ci


def audit():
    df=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    cluster=pd.read_csv(ROOT/'results_v21/audit/clusters.csv.gz',usecols=['day','query_index','component'])
    df=df.merge(cluster,on=['day','query_index'],validate='1:1')
    assert len(df)==31292
    act=pd.read_csv(OUT/'actions.csv',float_precision='round_trip')
    coverage={str(d):json.loads((OUT/f'coverage_{d}.json').read_text()) for d in range(5)}
    rows=[]
    for label,p in [(f'D{d}',df[df.day==d]) for d in range(5)]+[('early',df[df.day<3]),('late',df[df.day>=3]),('all',df)]:
        a=act[act.day.isin(p.day.unique())].drop(columns=['day']).groupby('name').sum()
        assert (a.n==len(p)).all()
        g=pd.MultiIndex.from_frame(p[['day','component']])
        for k in NAMES:
            delta=(p[k]-p.v109).to_numpy()
            est=ci(delta,np.ones(len(delta)),g)
            diff=a.loc[k]-a.loc['v109']
            click,contact=diff.weighted_opens/len(p),diff.weighted_contacts/len(p)
            np.testing.assert_allclose(click+contact,delta.mean(),rtol=0,atol=2e-15)
            rows.append(dict(period=label,model=k,n=len(p),coverage=sum(coverage[str(d)][k]['queries'] for d in p.day.unique()),
                reference=p.v109.mean(),ndcg=p[k].mean(),delta=delta.mean(),low=est['ci95'][0],high=est['ci95'][1],
                weighted=np.average(delta,weights=p.pooled_odds.to_numpy().clip(.2,5.)),opens=click,contacts=contact,
                open_slots=int(diff.open_slots),contact_slots=int(diff.contact_slots),
                better=int((delta>1e-14).sum()),worse=int((delta< -1e-14).sum())))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'paired.csv',index=False)
    print(table.to_string(index=False,float_format='%.8f'.__mod__))


if __name__=='__main__':
    audit()
