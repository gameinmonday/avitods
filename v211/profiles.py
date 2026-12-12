"""Profile-level pCTR and historical attention within one display, on the V209 ten."""
from v211.context import active,summaries,baseline,history,V209,V207,verify,ordered,execute,rerank,np,pd,ROOT,original,ci
from v203.check import paired,cold,trial,write,digest,PreparedNDCG,observe,compare
OUT=ROOT/'results_v211/profiles'
NAMES=['balanced','level','personal','guard','history']
ALL=['v209',*NAMES]
SPEC=dict(primary='balanced',anchor='V209 joint',
    sources={p:digest(ROOT/p) for p in ['v209/combine.py','v211/context.py','v211/early.py','v207/boost.py','v207/groups.py','v207/nested.py','results_v211/early/daily.csv']},
    motivation='The same search may include offers whose historical logical categories have different pCTR levels. Correct their shared level without changing order within a profile. No matching of prior searches, no fitted coefficients and no labels in the new corrections.',
    development='Only D0–2 diagnostics, 1146 positive displays with two or more profile signatures. For the V209 ten, log mean profile pCTR had negative utility residual on each day and z=-5.04 pooled. Profile share of historical views minus its fraction of total pCTR was positive each day with z=3.01. Exploratory, reused dates.',
    rule='Group by the same (prior category views, hours since last view, observed median category price) as V207. First term is minus log mean pCTR per profile. Second term is profile views over all profile views minus profile pCTR mass over all pCTR mass. Sum the terms, center across all offers, multiply by 0.10 and clip at ±0.10 as in V207. Sort only the current V209 ten. The guard control preserves the first place too.',
    controls='level and personal use each term in isolation. history uses the exact V207 trained adjustment on V209, including its unchanged D0. V207 is chronological and verified against its V201 results. The deterministic terms use D0 as well.',
    gate='Relative to V209 require D0–2 pooled, D3 including at least 3 of 5 parts, D4, late, all, weighted late/all and D0→4 positive. Inspect direct contact, sensitivity to missing history, and concentration of changes. No independent new dates.')
def offsets(b,a):
    act,ix,small=active(b,a)
    terms={k:np.zeros(len(a)) for k in ['level','personal','balanced']}
    if not len(ix):return terms
    profile=summaries(small,a[ix])
    def sumq(x):return np.add.reduceat(x,profile.starts)[profile.q]
    views=sumq(profile.views)
    personal=np.where(views>0,profile.views/np.maximum(1.,views)-profile.ctr/sumq(profile.ctr),0.)
    level=-np.log(profile.ctr/profile.n)
    for k,x in dict(level=level,personal=personal,balanced=level+personal).items():
        y=x[profile.code]
        centered=y-np.repeat(np.add.reduceat(y,small.starts)/small.sizes,small.sizes)
        terms[k][ix]=np.clip(.10*centered,-.10,.10)
        assert np.isfinite(terms[k]).all()
    return terms
def candidates(b,base,d):
    all_scores={k:rerank(b,base,v) for k,v in d.items()}
    winner=np.lexsort((b.d.item,-base,b.d.group))[b.starts]
    # The correction is clipped at ±0.10. A fixed +1 keeps the old first place.
    protected=d['balanced'].copy()
    protected[winner]=1.
    guard=rerank(b,base,protected)
    np.testing.assert_array_equal(guard[winner],0.)
    return dict(v209=base,balanced=all_scores['balanced'],level=all_scores['level'],
                personal=all_scores['personal'],guard=guard,history=all_scores['history'])
def run(b,a,s0,s,gap=False):
    day=int(b.d.name)
    h=1 if gap else min(day,3)
    raw=history(b,a,h,gap)
    control=rerank(b,s0,raw)
    if gap:
        ref=pd.read_csv(V207/'gap.csv').set_index('model')
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        assert abs(m.mean(control)-ref.at['history','ndcg'])<1e-14
    else:verify(b,control,V207,'history')
    adjustments=offsets(b,a)
    result=candidates(b,s,dict(adjustments,history=raw))
    prior=rerank(b,s,np.zeros(len(a)))
    stats={}
    for k in NAMES:
        change=result[k]!=prior
        assert not change[prior<=-10].any()
        stats[k]=dict(queries=int(np.logical_or.reduceat(change,b.starts).sum()),
            positions=int(change.sum()),winners=int((change&(prior==0)).sum()))
    write(OUT/('coverage_gap.json' if gap else f'coverage_{day}.json'),stats)
    return result
def score(b,a,z):
    return run(b,a,*baseline(b,a,z))
def report():
    table=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    reference=pd.read_csv(V209/'per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[table.index]
    np.testing.assert_array_equal(reference.joint,table.v209)
    table['component']=original().set_index('query_index').loc[table.index,'component']
    rows=[]
    for d,f in [*table.groupby('day'),('all',table),('early',table[table.day<3]),('late',table[table.day>=3]),('active',table[table.day>0]),('contacts',table[table.n_contacts>0]),*[(f'd3_{i}',s) for i,s in table[table.day==3].groupby('fold')]]:
        groups=pd.MultiIndex.from_frame(f[['day','component']])
        for name in NAMES:
            delta=(f[name]-f.v209).to_numpy()
            c=ci(delta,np.ones(len(f)),groups)
            rows.append(dict(period=str(d),model=name,n=len(f),candidate=f[name].mean(),v209=f.v209.mean(),delta=c['mean'],
                    low95=c['ci95'][0],high95=c['ci95'][1],weighted_delta=np.average(delta,weights=f.pooled_odds.clip(.2,5.)),
                    wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'vs_v209.csv',index=False)
    act=pd.read_csv(OUT/'actions.csv',float_precision='round_trip')
    ref=pd.read_csv(V209/'actions.csv',float_precision='round_trip').query("name=='joint'").set_index('day')
    cols=['weighted_opens','weighted_contacts','open_slots','contact_slots']
    for k in cols:act[k]-=act.day.map(ref[k])
    assert not act.loc[act.name=='v209',cols].to_numpy().any()
    act=act[act.name.isin(NAMES)].copy()
    assert not act[['open_slots','contact_slots']].to_numpy().any()
    act.to_csv(OUT/'actions_vs_v209.csv',index=False)
    summary=[]
    for k in NAMES:
        t=df[df.model==k].set_index('period')
        print(k,'vs V209 x 1e6',t.delta.mul(1e6).round(1).to_dict(),'weighted all/late',t.loc[['all','late'],'weighted_delta'].mul(1e6).round(1).tolist(),flush=True)
        s=act[act.name==k]
        for tag,f in [*s.groupby('day'),('all',s),('late',s[s.day>=3]),('early',s[s.day<3])]:
            op,con=f.weighted_opens.sum()/f.n.sum(),f.weighted_contacts.sum()/f.n.sum()
            assert abs(op+con-t.loc[str(tag),'delta'])<1.e-14
            summary.append(dict(period=tag,model=k,n=f.n.sum(),open_delta=op,contact_delta=con,open_slots=0,contact_slots=0))
    pd.DataFrame(summary).to_csv(OUT/'direct_vs_v209.csv',index=False)
def transfer(b,a,s0):
    ranking=execute(b,a,s0,True)['joint']
    s=ordered(b,s0,ranking)
    values=run(b,a,s0,s,True)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    ref=pd.read_csv(V209/'gap.csv').set_index('model')
    assert abs(m.mean(s)-ref.at['joint','ndcg'])<1e-14
    g=original().set_index('query_index').loc[m.group_ids[ok],'component'].to_numpy()
    prior=observe(b,m,ok,s)
    info=[]
    for k in NAMES:
        result=observe(b,m,ok,values[k])
        np.testing.assert_array_equal(result[:,2:],prior[:,2:])
        info.append(compare(k,prior,result,g))
    out=OUT.parent/'gap'
    out.mkdir(exist_ok=True,parents=True)
    t=pd.DataFrame(info).rename(columns={'v183':'v209'})
    t.to_csv(out/'vs_v209.csv',index=False)
    print(t.to_string(index=False),flush=True)
    return values
if __name__=='__main__':
    trial('v211/profiles.py',SPEC,OUT,score,ALL)
    paired(OUT,ALL)
    report()
    cold(OUT,transfer)
    pd.read_csv(OUT/'gap.csv').to_csv(OUT.parent/'gap/full.csv',index=False)
