"""Evaluate the 30-90s rule on matched late dates with a new view flag at every horizon."""
from v81.stress import stress79,changes,ROOT,np,pd,write,json,patch
from v102.burst import OUT as trial,effects,array
OUT=ROOT/'results_v102/stress'
def updates(b,a):
    shape=array(b,'offer_shape','v2/cache')
    cand=[];anchor=[]
    for h in stress79.s40.CUTS:
        x=a.copy()
        x[(a[:,8]>0)&(a[:,10]<h),8]=0
        old=changes(b.d.group,x)[0]['two_days']
        adj=effects(x,shape)['different']
        anchor.append(old);cand.append(old+adj)
    return cand,anchor,[]
def main():
    source=stress79.original()
    data=pd.read_csv(trial/'per_query.csv.gz',float_precision='round_trip')
    source=source.merge(data[['query_index','day','v81','different']],on=['day','query_index'],validate='1:1')
    source['recent_budget']=source.different
    source['retained_reference']=source.v81
    shares=np.array(json.loads((stress79.previous_stress.OUT/'report.json').read_text())['fractions'])
    prev=pd.read_csv(stress79.previous_stress.OUT/'summary.csv',float_precision='round_trip')
    old=pd.read_csv(ROOT/'results_v81/stress/summary.csv',float_precision='round_trip')
    samples={}
    for day in [3,4]:
        with patch.object(stress79,'price_changes',side_effect=updates):
            frames,*_=stress79.matched(day,source,shares,prev)
        for k,x in frames.items():
            x['different']=x.recent_budget;x['v81']=x.retained_reference
            before=old[(old.scenario==k)&(old.period==f'day{day}')&(old.model=='two_days')&(old.ref=='v67')].iloc[0]
            np.testing.assert_allclose(x.v81.mean(),before.ndcg,rtol=0,atol=2e-15)
            samples.setdefault(k,[]).append(x)
    rows=[]
    samples['full']=[source[source.day==i] for i in [3,4]]
    for k,frames in samples.items():
        f=pd.concat(frames,ignore_index=True)
        for period,x in [('day3',frames[0]),('day4',frames[1]),('late',f),('contacts',f[f.n_contacts>0])]:
            rows.extend(stress79.compare(x,k,period,['different'],['v81','v67','blend99']))
    out=pd.DataFrame(rows)
    OUT.mkdir(parents=True,exist_ok=True)
    out.to_csv(OUT/'summary.csv',index=False)
    write(OUT/'recipe.json',dict(masks=stress79.u.SPEC['seeds'],shares=shares.tolist(),cutoffs=stress79.s40.CUTS,
            checks='Recompute item-view attenuation, aligned on V81. All 12 reference means across two days identical to v81.stress. Paired intervals cluster by repeat graph.'))
    print(out[(out.scenario.isin(['test_mix','full']))&(out.period=='late')].to_string(index=False))
if __name__=='__main__':main()
