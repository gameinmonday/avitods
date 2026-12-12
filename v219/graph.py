"""Reorder V209's ten only where two other listings support the same signal."""
from v219.prepare import ROOT,check
from v219.early import graph,has
from v219.rules import shifts
from v219.distant import distant
from v210.against import current,paired,cold,rerank,np,pd,trial,write,digest,verify,ordered,middle
OUT=ROOT/'results_v219/graph'
NAMES=['joint','triad','remote','uncoupled']
ALL=['v209',*NAMES]
SPEC=dict(primary='joint',anchor='V209 joint',
    sources={p:digest(ROOT/p) for p in ['v210/against.py','v219/prepare.py','v219/graph.cpp','v219/early.py','v219/rules.py','v219/screen.py','v219/distant.py',
             'results_v219/manifest.json','results_v219/screen.csv','results_v219/distant.csv','results_v219/overlaps.csv']},
    proxy='Same chronological 48-feature logistic regressions as V209. Same-day means a difference greater than 90s and no greater than 86400s. Trusted means rounded logit >=1.5 or an identical normalized title with rounded logit >=0. Weak means rounded logit >=0. All graph edges are within the same slate.',
    development='Exploratory D0–2 only. Close triangles lost stability at the membership cutoff. Keep V209 ten. Remote links lost at the first three places. Restrict them to 4–10. Triad and remote separately had positive deltas on every early date in their chosen bands. Missing-link paths and unconfirmed cheap rivals dropped after negative early results. No target in graph calculation.',
    rule='Unseen only. Triad subtracts .30 for an edge to a trusted same-day peer if that peer has another co-post within (0,40] seconds that also has a weak link to the candidate. At the endpoint of a (0,40]s co-post with a shared weak neighbour subtract .20, or .30 if the co-post rival is cheaper. Take the larger penalty. Sort inside the incumbent ten. Remote subtracts .15 from candidates with a strong (>=1.5) link over 24h to a peer that has a trusted same-day edge to a weak neighbour of the candidate. Sort only places 4–10. Joint applies triad first, then remote in original score units. The uncoupled control uses a .05 penalty on places 4–10 with >=2 trusted distant peers but no requirement that they are related.',
    gate='Positive D0–2 pooled, D3 (three of five parts), D4, late, all, weighted late/all and D0→4 vs V209. Check direct contacts before any promotion. Dates reused.')
def terms(b,a,gap=False):
    x=graph(b,gap)
    unseen=a[:,8]==0
    triad=shifts(x,unseen)['triad']
    alt=distant(x,unseen)
    return triad,alt['remote'],alt['uncoupled']
def apply(b,s,d):
    triad,remote,uncoupled=d
    first=rerank(b,s,triad)
    second=middle(b,ordered(b,s,first),remote)
    return dict(v209=s,joint=second,triad=first,remote=middle(b,s,remote),uncoupled=middle(b,s,uncoupled))
def score(b,a,z):
    s=current(b,a,z)
    d=terms(b,a)
    write(OUT/f'coverage_{b.d.name}.json',{k:dict(n=int((v!=0).sum()),queries=int(np.logical_or.reduceat(v!=0,b.starts).sum())) for k,v in zip(NAMES[1:],d)})
    return apply(b,s,d)
def gap(b,a,s):
    return apply(b,s,terms(b,a,True))
def summary():
    t=pd.read_csv(OUT/'vs_v209.csv',float_precision='round_trip')
    act=pd.read_csv(OUT/'actions_vs_v209.csv')
    g=pd.read_csv(OUT/'gap.csv')
    screen=pd.read_csv(OUT.parent/'screen_daily.csv')
    remote=pd.read_csv(OUT.parent/'distant_daily.csv').rename(columns={'term':'model'})
    for k in NAMES[1:]:
        data=screen if k=='triad' else remote
        x=data[(data.model==k)&(data['mode']==('locked' if k=='triad' else 'middle'))].sort_values('day')
        y=t[(t.model==k)&t.period.isin(['0','1','2'])].sort_values('period')
        np.testing.assert_allclose(x.gain/x.n,y.delta,atol=1.e-14,rtol=0.)
    rows=[]
    for k in NAMES:
        a=t[t.model==k].set_index('period')
        c=act[act.name==k]
        info=dict(model=k,ndcg=a.at['all','candidate'],all=a.at['all','delta'],low95=a.at['all','low95'],high95=a.at['all','high95'],
            early=a.at['early','delta'],late=a.at['late','delta'],weighted=a.at['all','weighted_delta'],weighted_late=a.at['late','weighted_delta'],
            contacts=c.weighted_contacts.sum()/c.n.sum(),contacts_late=c.loc[c.day>=3,'weighted_contacts'].sum()/c.loc[c.day>=3,'n'].sum(),
            parts=int((a.loc[[f'd3_{j}' for j in range(5)],'delta']>0).sum()),gap=g.loc[g.model==k,'delta'].item())
        for j in range(5):info[f'd{j}']=a.at[str(j),'delta']
        info['passes']=bool(info['parts']>=3 and min(info[tag] for tag in ['early','late','d3','d4','weighted','weighted_late','all','gap'])>0)
        rows.append(info)
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT.parent/'summary.csv',index=False)
    print(frame.round(7).to_string(index=False),flush=True)
if __name__=='__main__':
    check()
    trial('v219/graph.py',SPEC,OUT,score,ALL)
    paired(OUT,NAMES)
    cold(OUT,gap)
    summary()
