"""Recompute both V209 and all seven neural networks when item views are hidden."""
import tempfile
from pathlib import Path
from v225.combine import OUT,NAMES,ROOT,SEEDS,raw,models,np,pd,ordered,middle
from v198.slate import rerank
from v223.rule import effects as pricing
from v219.early import graph
from v219.distant import distant
from v219.rules import shifts
from v216.missing import load
from v200.evaluate import CUTS,sample,report
from v201.sequence import signals,continuous,codes
from v196.scarcity import changes
from v204.early import proxy
from v204.rules import masks,plans
from v209.combine import OUT as ANCHOR
def factory(b,a,key,ix,small):
    day=int(b.d.name);h=1 if key=='gap' else 3
    x=codes()[small.d.rows]
    m=masks(proxy(b,key=='gap')[ix])
    full=np.stack([raw(None,s,day,h) for s in SEEDS]).astype(float)
    edge=graph(b,key=='gap')[ix]
    delta={k:v[ix] for k,v in pricing(b,a).items()}
    effects={}
    for cut in CUTS:
        v=a[ix].copy()
        v[(v[:,8]>0)&(v[:,10]<cut),8]=0
        pred=full.copy()
        if cut:
            touched=np.logical_or.reduceat((a[:,8]>0)&(a[:,10]<cut),b.starts)
            active=np.repeat(touched,b.sizes)
            for i,s in enumerate(SEEDS):
                pred[i,active]=load(s,h,day,cut)
        unseen=v[:,8]==0
        far=distant(edge,unseen)
        triangle=(shifts(edge,unseen)['triad'],far['remote'],far['uncoupled'])
        effects[cut]=(signals(small,v,x),plans(m,v[:,8]==0)['directed'],changes(small,v)['combined'],triangle,pred[:,ix])
    def assess(score,horizon):
        terms,cat,p,tri,logits=effects[horizon]
        prior=continuous(small,score,terms)
        v204=ordered(small,prior,rerank(small,prior,cat))
        ref=middle(small,v204,p)
        return dict(v209=ref,**models(small,ordered(small,v204,ref),tri,logits,delta))
    return assess
def evaluate():
    folder=OUT.parent/'checks'
    folder.mkdir(exist_ok=True,parents=True)
    data={};ids={}
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        stage=tmp/'stage';stage.mkdir()
        (tmp/'gap').mkdir()
        t=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
        ref=pd.read_csv(ANCHOR/'per_query.csv.gz',float_precision='round_trip')
        np.testing.assert_array_equal(t.query_index,ref.query_index)
        t['v209']=ref.joint
        t.to_csv(stage/'per_query.csv.gz',index=False)
        gap=pd.read_csv(OUT/'gap.csv')
        pd.concat([gap,pd.DataFrame([{'model':'v209','ndcg':gap.v209.iloc[0]}])]).to_csv(tmp/'gap/full.csv',index=False)
        for key in ['gap','d3','d4']:
            results,meta=sample(key,factory,stage,['v209',*NAMES])
            data[key]=dict(results,v183=results['v209'])
            ids[key]=meta
    for tag in ['gap','d3','d4','late']:
        values,replicas=report(data,ids,NAMES,['d3','d4'] if tag=='late' else [tag])
        t=pd.DataFrame(values).rename(columns={'v183':'v209'})
        m=pd.DataFrame(replicas).rename(columns={'v183':'v209'})
        ref=pd.read_csv(ANCHOR.parent/f'checks/{tag}_masks.csv')
        first=ref[(ref.ref=='v201')&(ref.model=='joint')].sort_values('rep')
        np.testing.assert_allclose(first.ndcg,m[m.model=='memory'].sort_values('rep').v209,rtol=0,atol=2.e-14)
        t.to_csv(folder/f'{tag}.csv',index=False)
        m.to_csv(folder/f'{tag}_masks.csv',index=False)
        print(tag,t[t.scenario=='test_mix'][['model','ndcg','delta','low95','high95','contact_delta']].round(6),m.assign(win=m.delta>0).groupby('model').win.sum().to_dict(),flush=True)
if __name__=='__main__':evaluate()
