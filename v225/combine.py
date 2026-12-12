"""Combine the V222 vote with the unchanged V223 price-per-GB bonus."""
from v219.graph import apply,terms
from v210.against import current,paired,cold,ROOT,trial,write,digest,np,pd,PreparedNDCG,verify,ordered,middle,original,ci,rerank
from v216.seed import SEEDS,raw,Blocks
from v222.guard import vote,evidence
from v223.rule import effects
OUT=ROOT/'results_v225/stack'
NAMES=['memory','before','inside','union']
SPEC=dict(primary='memory',anchor='V209 with V222 as intermediate',seeds=SEEDS,
    source={p:digest(ROOT/p) for p in ['v222/guard.py','v219/graph.py','v216/seed.py','v203/model.py','v203/train.py','v210/against.py','v223/memory.py','v223/rule.py']},
    rule='Apply the frozen graph, apply six-of-seven voting, then allow an unrestricted +.15 bonus for V223 memory. Controls apply bonus before V222, freeze membership, or use the broader V223 union. V223 memory chosen after seeing all dates including its better D3 and gap. No new parameter tuning.',
    gate='D0-2, both later days, three D3 parts, weighted late/all and D0 to D4. Inspect the contact contribution, per-family effects and sensitivity to missing views. All dates in previous use.')
def models(b,s,triad,x,changes,check=False):
    net=evidence(b,x)
    def advance(s):
        base=ordered(b,s,apply(b,s,triad)['joint'])
        return vote(b,base,net,6)
    ref=advance(s)
    if check:verify(b,ref,ROOT/'results_v222/vote','six')
    memory=changes['memory']
    return dict(memory=ref+memory,before=advance(s+memory),inside=rerank(b,ref,memory),union=ref+changes['union'])
def predict(d,b,a,s,gap=False):
    day=int(b.d.name);h=1 if gap else min(day,3)
    x=np.stack([raw(d,seed,day,h) for seed in SEEDS]).astype(float)
    return models(b,s,terms(b,a,gap),x,effects(b,a),not gap)
def report():
    t=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    t['ref']=pd.read_csv(ROOT/'results_v222/vote/per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[t.index,'six']
    t['component']=original().set_index('query_index').loc[t.index,'component']
    rows=[]
    for d,f in [*t.groupby('day'),('all',t),('early',t[t.day<3]),('late',t[t.day>=3]),('contacts',t[t.n_contacts>0]),*[(f'd3_{i}',s) for i,s in t[t.day==3].groupby('fold')]]:
        groups=pd.MultiIndex.from_frame(f[['day','component']])
        for k in NAMES:
            delta=(f[k]-f.ref).to_numpy()
            c=ci(delta,np.ones(len(f)),groups)
            rows.append(dict(period=str(d),model=k,n=len(f),candidate=f[k].mean(),v222=f.ref.mean(),delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],weighted_delta=np.average(delta,weights=f.pooled_odds.clip(.2,5.)),wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'vs_v222.csv',index=False)
    print(table.pivot(index='model',columns='period',values='delta')[['0','1','2','3','4','all','late']].mul(1.e6).round(1),flush=True)
if __name__=='__main__':
    d=Blocks('train')
    trial('v225/combine.py',SPEC,OUT,lambda b,a,z:predict(d,b,a,current(b,a,z)),NAMES)
    paired(OUT,NAMES)
    report()
    cold(OUT,lambda b,a,s:predict(d,b,a,s,True))
