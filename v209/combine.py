"""Combine two context signals using exactly the audited component parameters."""
from v203.check import anchor,zscore,paired,cold,rerank,np,pd,ROOT,trial,write,digest,PreparedNDCG,verify
from v180.context import ordered
from v204.early import validate
from v204.rules import offsets
from v196.scarcity import changes
from v186.context import original,ci
OUT=ROOT/'results_v209/combined'
PARTS=['catalog','budget']
NAMES=['joint','reversed','protected']
ALL=['v201',*PARTS,*NAMES]
SPEC=dict(primary='joint',anchor='V201 follow',
    source={p:digest(ROOT/p) for p in ['v203/check.py','v204/rules.py','v204/fit.py','v204/pairs.cpp','v196/scarcity.py','v196/history.py','v198/slate.py','v201/sequence.py','v180/context.py']},
    rule='Apply the frozen V204 directed correction inside V201 top ten, then V206 middle on the resulting places 4 to 10. Assign sorted pre-permutation V201 values to preserve the scale between stages. Controls reverse the two stages or restrict both to 4-10 simultaneously. No change to membership, no coefficient search.',
    gate='Positive on D0–2 aggregate, both D3 and D4, at least three D3 parts, positive normal and weighted late and all and D0 to D4. Check paired effects vs both components and masked history. No new dates.')
def middle(b,s,v):
    rank=np.arange(len(s))-np.repeat(b.starts,b.sizes)
    old=np.lexsort((b.d.item,-s,b.d.group))
    within=(rank>=3)&(rank<10)
    take=old[within]
    z=s[take]+v[take]
    new=old.copy()
    new[within]=take[np.lexsort((b.d.item[take],-z,b.d.group[take]))]
    result=np.empty(len(s),float)
    result[new]=-rank
    return result
def apply(b,s,d,p):
    catalog=rerank(b,s,d)
    budget=middle(b,s,p)
    joint=middle(b,ordered(b,s,catalog),p)
    rev=rerank(b,ordered(b,s,budget),d)
    fixed=middle(b,s,d+p)
    return dict(v201=s,catalog=catalog,budget=budget,joint=joint,reversed=rev,protected=fixed)
def execute(b,a,s,gap=False):
    pred=apply(b,s,offsets(b,a,gap)['directed'],changes(b,a)['combined'])
    if not gap:
        for folder,col,name in [('204/catalog','directed','catalog'),('206/interior','middle','budget')]:
            verify(b,pred[name],ROOT/f'results_v{folder}',col)
    return pred
def score(b,a,z):
    return execute(b,a,anchor(b,a,z))
def report():
    t=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    t['component']=original().set_index('query_index').loc[t.index,'component']
    rows=[]
    for d,f in [*t.groupby('day'),('all',t),('early',t[t.day<3]),('late',t[t.day>=3]),('contact',t[t.n_contacts>0]),*[(f'd3_{i}',s) for i,s in t[t.day==3].groupby('fold')]]:
        groups=pd.MultiIndex.from_frame(f[['day','component']])
        for k in NAMES:
            for ref in ['v201',*PARTS]:
                x=(f[k]-f[ref]).to_numpy()
                c=ci(x,np.ones(len(f)),groups)
                rows.append(dict(period=str(d),model=k,ref=ref,n=len(f),candidate=f[k].mean(),baseline=f[ref].mean(),delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],weighted=np.average(x,weights=f.pooled_odds.clip(.2,5.)),wins=int((x>1e-14).sum()),losses=int((x< -1e-14).sum())))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'pairs.csv',index=False)
    print(df.query("model=='joint'").pivot(index='ref',columns='period',values='delta')[['0','1','2','3','4','all','late']].mul(1.e6).round(1),flush=True)
if __name__=='__main__':
    validate()
    trial('v209/combine.py',SPEC,OUT,score,ALL)
    paired(OUT,ALL)
    report()
    cold(OUT,lambda b,a,s:execute(b,a,s,True))
    df=pd.read_csv(OUT/'gap.csv').rename(columns={'v201':'reference'})
    df['v183']=.3077665535445751
    dest=OUT.parent/'gap'
    dest.mkdir(exist_ok=True,parents=True)
    df[['model','ndcg']].to_csv(dest/'full.csv',index=False)
