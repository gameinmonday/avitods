"""Recompute both V209 and the new witness graph decisions as past views disappear."""
from v219.graph import OUT,ROOT,ALL,NAMES,check,apply,write,digest,ordered,rerank,middle,np,pd
from v219.distant import distant
from v219.early import graph
from v219.rules import shifts
from v209.checks import proxy,masks,plans,changes,signals,continuous,codes
from v200.evaluate import CUTS,sample,report,scenarios
DEST=OUT.parent/'checks'
def factory(b,a,key,ix,small):
    t=codes()[small.d.rows]
    m=masks(proxy(b,key=='gap')[ix])
    x=graph(b,key=='gap')[ix]
    solutions={}
    for h in CUTS:
        v=a[ix].copy()
        v[(v[:,8]>0)&(v[:,10]<h),8]=0
        unseen=v[:,8]==0
        far=distant(x,unseen)
        effects=(shifts(x,unseen)['triad'],far['remote'],far['uncoupled'])
        solutions[h]=(signals(small,v,t),plans(m,unseen)['directed'],changes(small,v)['combined'],effects)
    def score(base,h):
        step,cat,price,effects=solutions[h]
        first=continuous(small,base,step)
        second=ordered(small,first,rerank(small,first,cat))
        ref=ordered(small,first,middle(small,second,price))
        return apply(small,ref,effects)
    return score
def confirm(key,v):
    tab,reps=scenarios(v['v209'])
    folder=ROOT/'results_v209/checks'
    expected=pd.read_csv(folder/f'{key}.csv',dtype={'scenario':str}).query('model=="joint" and ref=="v201"').set_index('scenario')
    reference=pd.read_csv(folder/f'{key}_masks.csv').query('model=="joint" and ref=="v201"').sort_values('rep')
    np.testing.assert_allclose(reps[:,:,0].mean(1),reference.ndcg,rtol=0.,atol=2.e-15)
    for k,t in tab.items():assert abs(t[:,0].mean()-expected.at[k,'ndcg'])<1.e-14
    for name in NAMES:np.testing.assert_array_equal(v[name][:,:,2:],v['v209'][:,:,2:])
def run():
    check()
    DEST.mkdir(exist_ok=True,parents=True)
    gapdir=OUT.parent/'gap'
    gapdir.mkdir(exist_ok=True)
    g=pd.read_csv(OUT/'gap.csv',float_precision='round_trip')
    g[['model','ndcg']].to_csv(gapdir/'full.csv',index=False)
    g.to_csv(gapdir/'vs_v209.csv',index=False)
    data={};ids={}
    def emit(tag,keys):
        rows,reps=report(data,ids,NAMES,keys)
        table=pd.DataFrame(rows).rename(columns={'v183':'v209'})
        part=pd.DataFrame(reps).rename(columns={'v183':'v209'})
        table.to_csv(DEST/f'{tag}.csv',index=False)
        part.to_csv(DEST/f'{tag}_masks.csv',index=False)
        print(tag,table[table.scenario=='test_mix'][['model','ndcg','delta','low95','high95','weighted','contact_delta']].round(8).to_string(index=False),part.assign(won=part.delta>0).groupby('model').won.sum().to_dict(),flush=True)
    for key in ['gap','d3','d4']:
        s,meta=sample(key,factory,OUT,ALL)
        confirm(key,s)
        s['v183']=s.pop('v209')
        data[key]=s;ids[key]=meta
        emit(key,[key])
    emit('late',['d3','d4'])
    write(DEST/'recipe.json',dict(anchor='V209 joint',variants=NAMES,cuts=CUTS,
       sources={p:digest(ROOT/p) for p in ['v219/masked.py','v219/graph.py','v209/checks.py','v200/evaluate.py']},
       rule='Reset item-view flags and recompute V209, triad, remote, joint and uncoupled using identical V200 masks and full eligible slates. Graph edges require no user history.'))
if __name__=='__main__':run()
