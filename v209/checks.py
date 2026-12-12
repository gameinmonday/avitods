"""Full, old-history-only and missing-history counterparts with paired comparators."""
from v209.combine import OUT,ROOT,apply,changes,NAMES,ALL,PARTS,validate,pd,np
from v204.early import proxy
from v204.rules import masks,plans
from v200.evaluate import sample,scenarios,CUTS,compare,report
from v201.sequence import signals,continuous,codes
from pathlib import Path
import sys
def pipeline(b,a,key,ix,small):
    t=codes()[small.d.rows]
    m=masks(proxy(b,key=='gap')[ix])
    effects={}
    for h in CUTS:
        v=a[ix].copy()
        v[(v[:,8]>0)&(v[:,10]<h),8]=0
        effects[h]=(signals(small,v,t),plans(m,v[:,8]==0)['directed'],changes(small,v)['combined'])
    def apply_mask(base,h):
        step,cat,price=effects[h]
        first=continuous(small,base,step)
        return apply(small,first,cat,price)
    return apply_mask
def compare_all(samples,ids,keys,folder,tag):
    values={k:np.concatenate([samples[task][k] for task in keys],axis=1) for k in ALL}
    frame=pd.concat([ids[task] for task in keys])
    g=pd.MultiIndex.from_frame(frame[['day','component']])
    w=frame.pooled_odds.clip(.2,5.).to_numpy()
    packs={k:scenarios(v) for k,v in values.items()}
    for key,sub in [('v201','v201/checks'),('catalog','v204/checks'),('budget','v206/checks_v201')]:
        table=pd.read_csv(ROOT/f'results_{sub}/{tag}.csv')
        col={'v201':'follow','catalog':'directed','budget':'middle'}[key]
        table=table[table.model==col].set_index('scenario')
        tab,rep=packs[key]
        for s,x in tab.items():assert abs(x[:,0].mean()-table.loc[s,'ndcg'])<1.e-14,(s,key)
        ref=pd.read_csv(ROOT/f'results_{sub}/{tag}_masks.csv')
        np.testing.assert_allclose(rep[:,:,0].mean(1),ref[ref.model==col].ndcg,atol=2.e-14,rtol=0)
    rows=[];draws=[]
    for name in NAMES:
        current,draw=packs[name]
        for ref in ['v201',*PARTS]:
            base,b=packs[ref]
            rows.extend([dict(scenario=k,ref=ref,**compare(name,base[k],x,g,w)) for k,x in current.items()])
            draws.extend([dict(rep=j,ref=ref,**compare(name,u,x,g,w)) for j,(u,x) in enumerate(zip(b,draw))])
    t=pd.DataFrame(rows).rename(columns={'v183':'baseline'})
    m=pd.DataFrame(draws).rename(columns={'v183':'baseline'})
    t.to_csv(folder/f'{tag}.csv',index=False)
    m.to_csv(folder/f'{tag}_masks.csv',index=False)
    print(tag,t.query("scenario=='test_mix' and model=='joint'")[['ref','ndcg','delta','low95','high95','contact_delta']].round(6),m.query("model=='joint'").assign(win=m.delta>0).groupby('ref').win.sum().to_dict(),flush=True)
if __name__=='__main__':
    validate()
    samples={};ids={}
    folder=OUT.parent/'checks'
    folder.mkdir(exist_ok=True,parents=True)
    for key in ['gap','d3','d4']:
        samples[key],ids[key]=sample(key,pipeline,OUT,ALL)
        compare_all(samples,ids,[key],folder,key)
    compare_all(samples,ids,['d3','d4'],folder,'late')
