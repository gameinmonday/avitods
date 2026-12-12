"""Use the mean V229 LightGBM as an additional vote in the V225 pipeline."""
from v210.against import current,paired,cold,ROOT,trial,write,digest,np,pd,PreparedNDCG,verify,ordered,middle,original,ci,rerank,zscore
from v216.seed import SEEDS,raw,Blocks
from v222.guard import vote,evidence
from v223.rule import effects
from v219.graph import apply,terms
from v229.matched import predict as tree
OUT=ROOT/'results_v230/consensus'
NAMES=['blend','six','seven','after','alltrees']
SPEC=dict(primary='blend',anchor='V225 memory',
    source={p:digest(ROOT/p) for p in ['v222/guard.py','v219/graph.py','v223/rule.py','v229/matched.py','v230/guard.py']},
    rule='Keep the graph, six-vote threshold and price per GB. Average each individual V216 vote with the independent V229 tree ensemble. Controls: an eighth vote before memory using the averaged tree, with either six or seven votes required, apply trees after memory, or give all seven votes to the trees. All position interventions restricted to 4-10, .04 coefficient as in V222.',
    gate='Relative to V225 memory require positive early, both later days, three D3 parts, weighted late/all, gap, direct contacts on all and late. Exploratory, dates were reused.')
def predict(d,b,a,s,gap=False):
    day=int(b.d.name);h=1 if gap else min(day,3)
    x=np.stack([raw(d,seed,day,h) for seed in SEEDS]).astype(float)
    ref=ordered(b,s,apply(b,s,terms(b,a,gap))['joint'])
    bonus=effects(b,a)['memory']
    inc=evidence(b,x)
    v225=vote(b,ref,inc,6)+bonus
    if not gap:verify(b,v225,ROOT/'results_v225/stack','memory')
    else:
        metric=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        assert abs(metric.mean(v225)-.3082474116812688)<1e-14
    booster=.04*zscore(b,tree(d,day,h))
    votes=np.vstack([inc,booster[None,:]])
    return dict(blend=vote(b,ref,(inc+booster)*.5,6)+bonus,six=vote(b,ref,votes,6)+bonus,
        seven=vote(b,ref,votes,7)+bonus,after=middle(b,v225,booster),
        alltrees=vote(b,ref,np.repeat(booster[None,:],7,axis=0),6)+bonus)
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
    trial('v230/guard.py',SPEC,OUT,lambda b,a,z:predict(d,b,a,current(b,a,z)),NAMES)
    paired(OUT,NAMES)
    report()
    cold(OUT,lambda b,a,s:predict(d,b,a,s,True))
