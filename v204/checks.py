"""Reapply the frozen V204 primary under the exact V200 masks, vs V201."""
from v200.evaluate import sample,scenarios,CUTS,compare,pd,np
from v201.sequence import signals,continuous,codes
from v198.slate import rerank
from v204.early import validate,proxy
from v204.rules import masks,plans
from v204.catalog import OUT
NAMES=['v201','directed']
def pipeline(b,a,key,ix,small):
    titles=codes()[small.d.rows]
    m=masks(proxy(b,key=='gap')[ix])
    effects={}
    for h in CUTS:
        v=a[ix].copy()
        v[(v[:,8]>0)&(v[:,10]<h),8]=0
        effects[h]=(signals(small,v,titles),plans(m,v[:,8]==0)['directed'])
    def apply(base,h):
        d,shift=effects[h]
        s=continuous(small,base,d)
        return dict(v201=s,directed=rerank(small,s,shift))
    return apply
def report(samples,ids,keys,folder,tag):
    data={k:np.concatenate([samples[task][k] for task in keys],axis=1) for k in NAMES}
    f=pd.concat([ids[task] for task in keys])
    g=pd.MultiIndex.from_frame(f[['day','component']])
    w=f.pooled_odds.clip(.2,5.).to_numpy()
    base,b=scenarios(data['v201'])
    values,v=scenarios(data['directed'])
    rows=[dict(scenario=k,**compare('directed',base[k],x,g,w)) for k,x in values.items()]
    masks=[dict(rep=j,**compare('directed',u,x,g,w)) for j,(u,x) in enumerate(zip(b,v))]
    t=pd.DataFrame(rows).rename(columns={'v183':'v201'})
    m=pd.DataFrame(masks).rename(columns={'v183':'v201'})
    t.to_csv(folder/f'{tag}.csv',index=False)
    m.to_csv(folder/f'{tag}_masks.csv',index=False)
    print(tag,t[t.scenario=='test_mix'].to_string(index=False),int((m.delta>0).sum()),'positive replicas',flush=True)
if __name__=='__main__':
    validate()
    samples={};ids={}
    folder=OUT.parent/'checks'
    folder.mkdir(exist_ok=True,parents=True)
    for key in ['gap','d3','d4']:
        samples[key],ids[key]=sample(key,pipeline,OUT,NAMES)
        report(samples,ids,[key],folder,key)
    report(samples,ids,['d3','d4'],folder,'late')
