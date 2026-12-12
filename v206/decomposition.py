"""Audit protected membership and concentration of the V206 middle gain vs V201."""
from v206.interior import OUT,ROOT,verify_sources,run,np,pd,ci,current,original
from v194.common import dataset,PreparedNDCG,gap_data
from v194.sensitivity import terms
from v200.evaluate import observe

def day_frame(day):
    if day=='gap':
        b,a,_,m,base,_=gap_data()
    else:
        b,a,z=dataset(day)
        base=current(b,a,z)[0]
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    scores=run(b,a,base)
    rank=np.arange(len(base))-np.repeat(b.starts,b.sizes)
    old,new=[np.lexsort((b.d.item,-scores[k],b.d.group)) for k in ('v201','middle')]
    fixed=(rank<3)|(rank>=10)
    np.testing.assert_array_equal(old[fixed],new[fixed])
    ok=m.ideal>0
    before=observe(b,m,ok,scores['v201'])
    after=observe(b,m,ok,scores['middle'])
    np.testing.assert_array_equal(before[:,2:],after[:,2:])
    diff=after-before
    ref=original().set_index('query_index').loc[m.group_ids[ok]]
    out=pd.DataFrame(dict(day=day,component=ref.component.to_numpy(),delta=diff[:,0],contacts=diff[:,1],
                          opens=diff[:,0]-diff[:,1],changed=np.logical_or.reduceat(old!=new,b.starts)[ok],
                          pooled_odds=ref.pooled_odds.clip(.2,5.).to_numpy()))
    if day!='gap':
        old_values=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[m.group_ids[ok]]
        np.testing.assert_allclose(old_values.middle-old_values.v201,out.delta,rtol=0.,atol=2.e-15)
    return out


if __name__=='__main__':
    verify_sources()
    all_days=pd.concat([day_frame(d) for d in range(5)],ignore_index=True)
    gap=day_frame('gap')
    t=pd.read_csv(OUT/'direct_vs_v201.csv',dtype={'period':str}).query("model=='middle'").set_index('period')
    g=pd.read_csv(OUT.parent/'gap/vs_v201.csv').query("model=='middle'").iloc[0]
    diag=[];impact=[]
    for tag,a in [('all',all_days),('early',all_days[all_days.day<=2]),('late',all_days[all_days.day>=3]),('gap',gap),*all_days.groupby('day')]:
        ref=g if tag=='gap' else t.loc[str(tag)]
        np.testing.assert_allclose([a.contacts.mean(),a.opens.mean()],[ref.contact_delta,ref.open_delta],rtol=0,atol=1.e-14)
        impact.append(terms(a,tag))
        groups=pd.MultiIndex.from_frame(a[['day','component']])
        for kind in ['delta','opens','contacts']:
            x=a[kind].to_numpy()
            r=ci(x,np.ones(len(x)),groups)
            diag.append(dict(period=tag,metric=kind,queries=len(x),top10_changes=int(a.changed.sum()),delta=r['mean'],
                    low95=r['ci95'][0],high95=r['ci95'][1],weighted=np.average(x,weights=a.pooled_odds),
                    wins=int(np.sum(x>1.e-14)),losses=int(np.sum(x< -1.e-14))))
    t=pd.DataFrame(diag)
    t.to_csv(OUT/'parts.csv',index=False)
    pd.DataFrame(impact).to_csv(OUT/'sensitivity.csv',index=False)
    print(t.iloc[:12].to_string(index=False),flush=True)
    verify_sources()
