"""V219 with pairwise voting by seven V216 networks on positions 4-10."""
from v219.graph import apply,terms
from v210.against import current,paired,cold,ROOT,trial,write,digest,np,pd,PreparedNDCG,verify,ordered,middle,original,ci
from v216.seed import SEEDS,raw,Blocks
from v222.guard import vote,evidence
OUT=ROOT/'results_v222/vote'
NAMES=['six','seven','five','pool','without_graph']
SPEC=dict(primary='six',anchor='V209 and V219 joint',seeds=SEEDS,
    source={p:digest(ROOT/p) for p in ['v222/guard.py','v219/graph.py','v216/seed.py','v203/model.py','v203/train.py','v210/against.py']},
    rule='Apply the frozen graph, then exchange adjacent pairs on positions 4-10 only if both the average and at least six of seven blends agree on the exchange. Odd-even sort with seven passes. Repeat with unanimous and five-vote requirement, no requirement, and without the graph. Preexisting network scale .04.',
    gate='D0-2, both later days, three D3 parts, weighted late/all and D0 to D4 vs both anchors. Inspect the contact contribution and sensitivity to missing views. All dates in previous use.')
def models(b,s,triad,x,check=False):
    first=ordered(b,s,apply(b,s,triad)['joint'])
    if check:verify(b,first,ROOT/'results_v219/graph','joint')
    net=evidence(b,x)
    result={k:vote(b,first,net,n) for k,n in [('six',6),('seven',7),('five',5),('pool',0)]}
    result['without_graph']=vote(b,s,net,6)
    if check:
        np.testing.assert_array_equal(result['pool'],ordered(b,first,middle(b,first,net.mean(0))))
    return result
def predict(d,b,a,s,gap=False):
    day=int(b.d.name);h=1 if gap else min(day,3)
    x=np.stack([raw(d,seed,day,h) for seed in SEEDS]).astype(float)
    return models(b,s,terms(b,a,gap),x,True if not gap else False)
def report():
    t=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    t['ref']=pd.read_csv(ROOT/'results_v219/graph/per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[t.index,'joint']
    t['component']=original().set_index('query_index').loc[t.index,'component']
    rows=[]
    for d,f in [*t.groupby('day'),('all',t),('early',t[t.day<3]),('late',t[t.day>=3]),('contacts',t[t.n_contacts>0]),*[(f'd3_{i}',s) for i,s in t[t.day==3].groupby('fold')]]:
        groups=pd.MultiIndex.from_frame(f[['day','component']])
        for k in NAMES:
            delta=(f[k]-f.ref).to_numpy()
            c=ci(delta,np.ones(len(f)),groups)
            rows.append(dict(period=str(d),model=k,n=len(f),candidate=f[k].mean(),v219=f.ref.mean(),delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],weighted_delta=np.average(delta,weights=f.pooled_odds.clip(.2,5.)),wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'vs_v219.csv',index=False)
    print(table.pivot(index='model',columns='period',values='delta')[['0','1','2','3','4','all','late']].mul(1.e6).round(1),flush=True)
if __name__=='__main__':
    d=Blocks('train')
    trial('v222/compare_models.py',SPEC,OUT,lambda b,a,z:predict(d,b,a,current(b,a,z)),NAMES)
    paired(OUT,NAMES)
    report()
    cold(OUT,lambda b,a,s:predict(d,b,a,s,True))
