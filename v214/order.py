"""Move one unchanged category-profile correction earlier in the V209 permutation sequence."""
from unittest.mock import patch
from v211 import profiles as parent
from v211.profiles import offsets as profile_terms
from v211.context import active,history,V209,V207,verify,ordered,execute,rerank,np,pd,ROOT,original,ci
from v209.combine import middle,changes,offsets,anchor
from v203.check import paired,cold,trial,write,digest,PreparedNDCG
OUT=ROOT/'results_v214/order'
PRIOR=parent.OUT
NAMES=['between','first','level','balanced']
ALL=['v209',*NAMES]
MATCH=dict(between='history',first='history',level='level',balanced='balanced')
SPEC=dict(primary='between',anchor='V209 joint',
    sources={p:digest(ROOT/p) for p in ['v209/combine.py','v211/context.py','v211/profiles.py','v207/boost.py','v207/nested.py','results_v211/profiles/per_query.csv.gz']},
    motivation='The same V207 adjustment has a different incremental contribution before and after V209 on only 36 positive displays. Some changes repeat or undo V206 price-side reorderings. Preserve V206 as the final stage and test insertion of the fixed profile terms beforehand.',
    rule='V201, V204 directed inside ten, V207 history inside ten, V206 middle on places 4 to 10. Assign the sorted continuous V201 values to the current ranking between each step.',
    controls='first instead applies V207 before both V204 and V206. level and balanced insert the corresponding unchanged V211 terms immediately before V206. No new coefficients. Verify exact V207 and V211 evaluations on their original anchors.',
    gate='Relative to V209 require D0–2 aggregate, D3 including at least three positive groups, D4, late, all, weighted late/all and D0→4 positive. Check masked outcomes if promising. All dates already used by V211.')
def intervene(b,s,cat,price,d):
    catalog=rerank(b,s,cat)
    post=ordered(b,s,catalog)
    joint=middle(b,post,price)
    def finish(v):return middle(b,ordered(b,s,v),price)
    between=finish(rerank(b,post,d['history']))
    early=ordered(b,s,rerank(b,s,d['history']))
    first=finish(rerank(b,early,cat))
    return dict(v209=joint,between=between,first=first,level=finish(rerank(b,post,d['level'])),
                balanced=finish(rerank(b,post,d['balanced'])))
def local(b,a,day,gap=False):
    x=profile_terms(b,a)
    x['history']=history(b,a,1 if gap else min(day,3),gap)
    return x
def replace(b,s,ranks,ix,part,c,p,d):
    # The rules are identically zero outside displays with multiple profile
    # signatures. Compute the additional stages on entire affected displays.
    updates=intervene(part,s[ix],c[ix],p[ix],{k:v[ix] for k,v in d.items()})
    np.testing.assert_array_equal(updates['v209'],ranks[ix])
    result={k:ranks.copy() for k in ALL}
    for k in NAMES:
        result[k][ix]=updates[k]
        np.testing.assert_array_equal(result[k]>-10,ranks>-10)
    return result
def overlap(b,a,s,stages,d,gap):
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    day=int(b.d.name)
    observed={}
    for key in ['v201','catalog','budget','joint']:
        base=ordered(b,s,stages[key])
        x=rerank(b,base,d['history'])
        observed[key]=(m.per_query(x)-m.per_query(base))[ok]
        if key in ['v201','joint']:
            folder=V207 if key=='v201' else PRIOR
            if gap:
                ref=pd.read_csv(folder/'gap.csv').set_index('model')
                assert abs(m.mean(x)-ref.at['history','ndcg'])<1.e-14
            else:verify(b,x,folder,'history')
    a0=observed['v201']
    final=observed['joint']
    cat=observed['catalog']
    bud=observed['budget']
    def different(x,y):return abs(x-y)>1.e-14
    change=different(final,a0)
    catalog=change&~different(cat,final)&~different(bud,a0)
    budget=change&~different(bud,final)&~different(cat,a0)
    both=change&~(catalog|budget)
    assert not (budget&catalog).any()
    rows=[]
    for group,mask in [('every',np.ones(len(final),bool)),('changed',change),('catalog',catalog),('budget',budget),('interaction',both)]:
        rows.append(dict(group=group,n=len(final),affected=int(mask.sum()),before=a0[mask].sum()/len(final),
            after=final[mask].sum()/len(final),difference=(final-a0)[mask].sum()/len(final),
            active_before=int(np.count_nonzero(mask&different(a0,0.))),active_after=int(np.count_nonzero(mask&different(final,0.))),
            active_both=int(np.count_nonzero(mask&different(a0,0.)&different(final,0.))),contacts=int((mask&(np.maximum.reduceat(b.d.y,b.starts)[ok]==3)).sum())))
    tag='gap' if gap else str(day)
    pd.DataFrame(rows).to_csv(OUT/f'overlap_{tag}.csv',index=False)
def run(b,a,s,prior=None,gap=False):
    day=int(b.d.name)
    stages=execute(b,a,s,gap)
    ranks=stages['joint']
    if not gap:verify(b,ranks,V209,'joint')
    else:np.testing.assert_array_equal(ordered(b,s,ranks),prior)
    terms=local(b,a,day,gap)
    overlap(b,a,s,stages,terms,gap)
    mask,ix,part=active(b,a)
    if not gap:
        for key in ['level','balanced']:verify(b,rerank(b,ordered(b,s,ranks),terms[key]),PRIOR,key)
    cat=offsets(b,a,gap)['directed']
    price=changes(b,a)['combined']
    result=replace(b,s,ranks,ix,part,cat,price,terms)
    assert all((np.abs(v[~np.repeat(mask,b.sizes)])<1.e-12).all() for v in terms.values())
    if not gap and day==0:
        np.testing.assert_array_equal(result['first'],ranks)
        np.testing.assert_array_equal(result['between'],ranks)
    stats={}
    for k in NAMES:
        change=result[k]!=ranks
        assert not change[ranks<=-10].any()
        stats[k]=dict(queries=int(np.logical_or.reduceat(change,b.starts).sum()),
            positions=int(change.sum()),winners=int((change&(ranks==0)).sum()))
    write(OUT/('coverage_gap.json' if gap else f'coverage_{day}.json'),stats)
    return result
def score(b,a,z):
    return run(b,a,anchor(b,a,z))
def reconcile():
    f=pd.concat([pd.read_csv(OUT/f'overlap_{k}.csv').assign(period=str(k)) for k in [0,1,2,3,4,'gap']])
    f.to_csv(OUT/'overlap.csv',index=False)
    assert f[(f.group=='changed')&(f.period!='gap')].affected.sum()==36
    print('V207 non-additive queries by intervention',flush=True)
    print(f[f.group!='every'].pivot(index='period',columns='group',values='affected').to_string(),flush=True)
    current=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    old=pd.read_csv(PRIOR/'per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[current.index]
    np.testing.assert_array_equal(current.v209,old.v209)
    current['component']=original().set_index('query_index').loc[current.index,'component']
    rows=[]
    for d,t in [*current.groupby('day'),('all',current),('late',current[current.day>=3])]:
        group=pd.MultiIndex.from_frame(t[['day','component']])
        for k,r in MATCH.items():
            x=(t[k]-old.loc[t.index,r]).to_numpy()
            c=ci(x,np.ones(len(x)),group)
            rows.append(dict(period=str(d),model=k,prior=r,n=len(x),delta=x.mean(),low95=c['ci95'][0],high95=c['ci95'][1],wins=int((x>1e-14).sum()),losses=int((x< -1.e-14).sum())))
    pd.DataFrame(rows).to_csv(OUT/'vs_v211.csv',index=False)
if __name__=='__main__':
    trial('v214/order.py',SPEC,OUT,score,ALL)
    paired(OUT,ALL)
    with patch.multiple(parent,OUT=OUT,NAMES=NAMES,run=run):
        parent.report()
        cold(OUT,parent.transfer)
    pd.read_csv(OUT/'gap.csv').to_csv(OUT.parent/'gap/full.csv',index=False)
    reconcile()
