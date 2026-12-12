"""Ask the original V6 micro-models to review wider quantity adjustments only."""
from v210.against import current,paired,cold,ROOT,trial,write,digest,np,pd,PreparedNDCG,verify,ordered,middle,original,ci,rerank
from v216.seed import SEEDS,raw,Blocks
from v222.guard import vote,evidence
from v223.rule import effects
from v219.graph import apply,terms
from v176.guard import guard,heads
from v178.edge import edge
from pathlib import Path
OUT=ROOT/'results_v228/rescue'
NAMES=['veto','majority','edge','inside','small','protect_memory']
SPEC=dict(primary='veto',anchor='V225 memory',
    source={p:digest(ROOT/p) for p in ['v222/guard.py','v219/graph.py','v223/rule.py','v176/guard.py','v178/edge.py']},
    rule='Begin with V225 memory. Apply the remaining V223 union bonus only if one or more of three V6 micro-models expects nonnegative discounted contact gain. Controls require two votes, use the historical V178 edge-only veto, or freeze the entire top ten or first three positions plus top-ten membership. One further control guards memory itself. No training.',
    motivation='The broad union bonus wins on the full panel, but fails D3 and the transfer test. All dates in prior use. A positive in-sample gain alone is not a reason to release.',
    gate='Relative to V225 memory require positive early, both later days, three D3 parts, weighted late/all, gap, direct contacts on all and late. Exploratory.')
def predict(d,b,a,s,gap=False):
    day=int(b.d.name);h=1 if gap else min(day,3)
    x=np.stack([raw(d,seed,day,h) for seed in SEEDS]).astype(float)
    ref=ordered(b,s,apply(b,s,terms(b,a,gap))['joint'])
    ref=vote(b,ref,evidence(b,x),6)
    d=effects(b,a)
    base=ref+d['memory']
    more=ref+d['union']
    if not gap:
        for name,value in [('memory',base),('union',more)]:verify(b,value,ROOT/'results_v225/stack',name)
        prob=heads(b)
    else:
        path=Path('/tmp/gap98')
        np.testing.assert_array_equal(b.d.rows,np.load(path/'provenance/test_rows.npy'))
        prob=np.stack([np.load(path/f'gap_networks/{s}.npy') for s in (20262,67031,67049)])
    np.testing.assert_allclose(prob.sum(2),1.,atol=2e-6,rtol=0.)
    g=guard(b,base,more,prob)
    active=np.repeat(np.logical_or.reduceat(more!=base,b.starts),b.sizes)
    safe=ordered(b,base,edge(b,a,base,more,prob)['veto'])
    step=more-base
    return dict(veto=g['rescue'],majority=g['majority'],edge=np.where(active,safe,base),
        inside=rerank(b,base,step),small=middle(b,base,step),protect_memory=guard(b,ref,base,prob)['rescue'])
def report():
    t=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    t['ref']=pd.read_csv(ROOT/'results_v225/stack/per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[t.index,'memory']
    t['component']=original().set_index('query_index').loc[t.index,'component']
    rows=[]
    for d,f in [*t.groupby('day'),('all',t),('early',t[t.day<3]),('late',t[t.day>=3]),('contacts',t[t.n_contacts>0]),*[(f'd3_{i}',s) for i,s in t[t.day==3].groupby('fold')]]:
        groups=pd.MultiIndex.from_frame(f[['day','component']])
        for k in NAMES:
            delta=(f[k]-f.ref).to_numpy()
            c=ci(delta,np.ones(len(f)),groups)
            rows.append(dict(period=str(d),model=k,n=len(f),candidate=f[k].mean(),v225=f.ref.mean(),delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],weighted_delta=np.average(delta,weights=f.pooled_odds.clip(.2,5.)),wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'vs_v225.csv',index=False)
    print(table.pivot(index='model',columns='period',values='delta')[['0','1','2','3','4','all','late']].mul(1.e6).round(1),flush=True)
if __name__=='__main__':
    d=Blocks('train')
    trial('v228/protect.py',SPEC,OUT,lambda b,a,z:predict(d,b,a,current(b,a,z)),NAMES)
    paired(OUT,NAMES)
    report()
    cold(OUT,lambda b,a,s:predict(d,b,a,s,True))
