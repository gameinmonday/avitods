"""Small connected market clusters with the same chronological cut as V248."""
from v255.cluster_screen import signs,market_views,flags,read,national,clusters
from v255.order import ROOT,np,pd,digest,write,direct,report,order
OUT=ROOT/'results_v255/clusters/order'
NAMES=['isolated','nearby','persistent','durable','cluster']
SPEC=dict(primary='isolated',alternatives=NAMES,anchor='V248 penalty',
    sources={k:digest(ROOT/k) for k in ('v240/peers.cpp','v240/build.py','v255/market.py','v255/features.py',
       'v255/cluster_index.py','v255/cluster_screen.py','v246/directions.py','v250/base.py','results_v255/clusters/early/screen_summary.csv')},
    schedule='D0 opposite query text fold including a separate graph for each side. D1 D0, D2 D0-1, D3 and D4 D0-2, gap D0. No target column in retrieval or clustering.',
    graph='An item displayed in d distinct markets contributes 1/(d-1) per pair. Require weight at least 5, sort links by shared weight divided by the geometric mean of market inventory sizes, merge greedily up to four locations per cluster. No links for unseen markets. In the new archive, deduplicate listings within market clusters and retrieve by category and title as before.',
    rules='All shifts subtract .10 on previously unseen positive-price items. Require at least 5 peers for each reference used. A low price means bottom quartile while relative pCTR ranks in the top quartile. Isolated requires low price locally and nationally but not in an available wider cluster. Preserve first and all positions after 10.',
    controls='Other variants rerank the first 10. Nearby requires low price locally and a higher local premium than the median among at least 3 rows with the same local-cluster comparisons. Persistent requires all three low-price conditions. Durable requires low price locally and in cluster with both premiums above their typical level. Cluster uses the wider market alone for low price and requires its premium above the typical level.',
    development='Screened seven fixed shifts with and without protecting the winner. Isolated was the only candidate ahead on each early date, with +10.67 x 1e-6 from 21 wins and 11 losses. Persistent led on early pooled metric but D0 was negative. Tiny samples. Original unclustered V255 had negative cold transfer, so pay attention to gap checks.',
    gate='Assess net gains over V248 in early, D3 with 3/5 groups, D4, late, all, weighted late/all and D0 to D4. Inspect contacts, masks and winner sensitivity. Multiple reuse of these validation dates.')

def terms(v):
    return {k:(-.10*v[k],2 if k=='isolated' else 1,10) for k in NAMES}

def score(b,a,s,gap):
    key='gap' if gap else str(b.d.name)
    effects=terms(signs(key,b,a))
    result=order(b,s,effects)
    rank=np.empty(len(s),float)
    rank[np.lexsort((b.d.item,-s,b.d.group))]=-(np.arange(len(s))-np.repeat(b.starts,b.sizes))
    coverage={}
    for k,r in result.items():
        updated=rank!=r
        assert np.all(rank[updated]>-10.) and np.all(r[updated]>-10.)
        coverage[k]=dict(queries=int(np.logical_or.reduceat(updated,b.starts).sum()),
            positions=int(updated.sum()),corrections=int((effects[k][0]!=0.).sum()),
            winners=int(((rank==0)&updated).sum()))
    assert not coverage['isolated']['winners']
    write(OUT/f'coverage_{key}.json',coverage)
    return result

def masked():
    from v250.masked import CUTS,evaluate
    def factory(b,a,key,ix,small):
        stamp=key if key=='gap' else key[1]
        normal=national(stamp)[ix]
        archive=read(stamp)[ix]
        broad=clusters(stamp)[ix]
        masks={}
        for cut in CUTS:
            v=a[ix,:11].copy()
            v[(v[:,8]>0)&(v[:,10]<cut),8]=0
            masks[cut]=terms(flags(market_views(small,v,archive,normal,broad)))
        return lambda base,cut:order(small,base,masks[cut])
    evaluate(OUT,NAMES,factory)

if __name__=='__main__':
    import sys
    if '--masked' in sys.argv:masked()
    else:
        report('v255/clusters.py',SPEC,OUT,NAMES,score)
        direct(OUT,NAMES)
