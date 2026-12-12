"""Combine the V201 view bonus and V199 short-title adjustments, keeping V201 membership."""
from v186.context import current,against,trial,ROOT,np,pd,write,digest,verify,original,ci
from v199.middle import terms,rerank,codes,OUT as SHORT
from v201.sequence import OUT as PRIOR
from v194.interval import timing
OUT=ROOT/'results_v205/coupled'
NAMES=['joint','guard','common','combined']
SPEC=dict(primary='joint',anchor='V201 follow',
    sources={p:digest(ROOT/p) for p in ('v186/context.py','v194/interval.py','v198/slate.py','v199/evidence.py','v199/middle.py','v201/sequence.py')},
    motivation='The V199 middle correction applies to unseen short titles only. The V194 following bonus applies to previously viewed items only. Their direct effects do not overlap, although changes can interact through ranks. V199 has broad uncertainty in D0→4. The first discount jump exceeds .36, which can dominate several successful changes below it.',
    rule='Apply the V194 following bonus, keep the resulting ten, and reorder jointly using V198 reordered and V199 middle.',
    controls='guard also freezes the V201 winner. common replaces V199 middle with V199 common. combined keeps the V201 winner and applies both non-overlapping V199 effects inside the remaining nine.',
    gate='Relative to V201 follow require positive D0–2 aggregate, D3 including at least three positive groups, D4, late, all, weighted late/all. Check history masks on D3+D4 and D0→4, direct contact utility and sensitivity to the largest effects. Dates reused, no new holdout.')
def signals(b,a,x):
    seen=.18*(timing(b,a)['earlier']<=600.)
    reordered,t=terms(b,a,x)
    middle=t['middle'];common=t['common']
    assert np.max((seen!=0).astype(int)+(reordered!=0)+(middle!=0)+(common!=0))<=1
    return seen,reordered,middle,common
def candidates(b,base,d):
    seen,discount,middle,common=d
    prior=base+seen
    ref=rerank(b,prior,discount)
    winner=ref==0
    ten=ref>-10
    rank=np.arange(len(base))-np.repeat(b.starts,b.sizes)
    def keep(effect):
        target=prior+np.where(ten,discount+effect,0.)
        tier=np.where(winner,0,np.where(ten,1,2))
        order=np.lexsort((b.d.item,-target,tier,b.d.group))
        result=np.empty_like(target)
        result[order]=-rank
        np.testing.assert_array_equal(result[winner|~ten],ref[winner|~ten])
        return result
    result=dict(joint=rerank(b,prior,discount+middle),guard=keep(middle),
                common=rerank(b,prior,discount+common),combined=keep(middle+common))
    for k,target in result.items():
        np.testing.assert_array_equal(target[~ten],ref[~ten])
    return ref,result
def score(b,a,z):
    s=current(b,a,z)[0]
    d=signals(b,a,codes()[b.d.rows])
    ref,result=candidates(b,s,d)
    verify(b,ref,PRIOR,'follow')
    verify(b,rerank(b,s,d[1]+d[2]),SHORT,'middle')
    verify(b,rerank(b,s,d[1]+d[3]),SHORT,'common')
    write(OUT/f'coverage_{b.d.name}.json',{k:dict(rows=int((v!=ref).sum()),queries=int(np.logical_or.reduceat(v!=ref,b.starts).sum()),
            winners=int(((ref==0)&(v!=0)).sum())) for k,v in result.items()})
    return result
def paired():
    a=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    ref=pd.read_csv(PRIOR/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    a['v201']=ref.loc[a.query_index,'follow'].to_numpy()
    a['component']=original().set_index('query_index').loc[a.query_index,'component'].to_numpy()
    rows=[]
    for d,f in [*a.groupby('day'),('all',a),('early',a[a.day<3]),('late',a[a.day>=3]),('contacts',a[a.n_contacts>0]),*[(f'd3_{i}',v) for i,v in a[a.day==3].groupby('fold')]]:
        groups=pd.MultiIndex.from_frame(f[['day','component']])
        for k in NAMES:
            delta=(f[k]-f.v201).to_numpy()
            c=ci(delta,np.ones(len(f)),groups)
            rows.append(dict(period=str(d),model=k,n=len(f),candidate=f[k].mean(),v201=f.v201.mean(),delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],
                        weighted_delta=np.average(delta,weights=f.pooled_odds.clip(.2,5.)),wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'vs_v201.csv',index=False)
    act=pd.read_csv(OUT/'actions.csv')
    base=pd.read_csv(PRIOR/'actions.csv')
    base=base[base.name=='follow'].set_index('day')
    act=act[act.name.isin(NAMES)].copy()
    for col in ['weighted_opens','weighted_contacts','open_slots','contact_slots']:
        act[col]-=act.day.map(base[col])
    assert not act[['open_slots','contact_slots']].to_numpy().any()
    act.to_csv(OUT/'actions_vs_v201.csv',index=False)
    for k in NAMES:
        t=table[table.model==k].set_index('period')
        print(k,'vs V201 x 1e6',t.delta.mul(1e6).round(1).to_dict(),'weighted all/late',t.loc[['all','late'],'weighted_delta'].mul(1e6).round(1).tolist())
    print(act.drop(columns='day').groupby('name').sum().to_string())
if __name__=='__main__':
    trial('v205/coupled.py',SPEC,OUT,score,NAMES)
    against(OUT,NAMES)
    paired()
