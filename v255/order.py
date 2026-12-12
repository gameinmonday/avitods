"""Local-market price comparison over the frozen V248 ranking."""
from v250.base import ROOT,report,digest,np,pd,write,ANCHOR
from v255.features import observations
from v255.rules import terms,NAMES,order
from v255.screen import signs
OUT=ROOT/'results_v255/order'
SPEC=dict(primary='repeated',alternatives=NAMES,anchor='V248 penalty',
    inputs={k:digest(ROOT/k) for k in ('v240/peers.cpp','v240/build.py','v255/market.py','v255/features.py',
       'v255/rules.py','v255/screen.py','v255/early.py','v246/directions.py','v250/base.py','results_v255/early/screen_summary.csv')},
    schedule='D0 opposite query text fold. D1 D0, D2 D0-1, D3 and D4 D0-2, gap D0, test D0-4. No targets in archive.',
    mechanism='All search locations are constant per display on D0–2. Estimate a location-specific log-price index by product type. Require other historical listings in the same category and location, with V240 title retrieval. Keep a distinct snapshot per listing in each location. Exclude the current ID. Compare the location-specific percentiles of price and relative pCTR with the national percentiles. Estimate the common market premium from the median matched log ratio in this display.',
    rule='On unseen listings only, subtract .10 when both the V240 and local price ranks are <=.25 and both contextual pCTR ranks >=.75. Both reference sets must have at least five listings. Only reorder the first ten places of V248.',
    controls='Pinned leaves the first place unchanged. Active uses the local rule without national corroboration. High market applies active when both references have support and the local premium exceeds the matched display median. Index subtracts .10 times tanh of the market-adjusted premium, on places 2–10.',
    development='On D0–2, the cheapest local quartile among strong pCTR candidates had negative allocation residuals and negative near-tie gains each day under V248. Screened nine changes at the fixed .10 scale with 3 position scopes. Repeated inside the top ten led (+147.16 x 1e-6 from V248, contact +9.42). D0 negative, D1 and D2 positive. The observed gains may be driven by rare winner changes.',
    gate='Assess net gains over V248 in early, D3 with 3/5 groups, D4, late, all, weighted late/all and D0 to D4. Inspect contacts, masks and winner sensitivity. Multiple reuse of these validation dates.')

def score(b,a,s,gap):
    key='gap' if gap else str(b.d.name)
    v=observations(key,b,a)
    d=terms(v)
    verify=signs(v)
    for k in NAMES:np.testing.assert_array_equal(d[k][0],.10*verify['repeated' if k=='pinned' else k])
    result=order(b,s,d)
    rank=np.empty(len(s),float)
    rank[np.lexsort((b.d.item,-s,b.d.group))]=-(np.arange(len(s))-np.repeat(b.starts,b.sizes))
    coverage={}
    for k,r in result.items():
        updated=rank!=r
        assert np.all(rank[updated]>-10.) and np.all(r[updated]>-10.)
        coverage[k]=dict(queries=int(np.logical_or.reduceat(updated,b.starts).sum()),
            positions=int(updated.sum()),corrections=int((d[k][0]!=0.).sum()),
            winners=int(((rank==0)&updated).sum()))
    write(OUT/f'coverage_{key}.json',coverage)
    return result

def direct(folder,names):
    t=pd.read_csv(folder/'vs_v248.csv').set_index(['model','period'])
    act=pd.read_csv(folder/'actions_vs_v248.csv')
    old=pd.read_csv(ANCHOR/'gap.csv').set_index('model').loc['penalty']
    gap=pd.read_csv(folder/'gap.csv').set_index('model')
    records=[]
    cols=['open_delta','contact_delta','open_slots','contact_slots']
    for k in names:
        a=act[act.name==k]
        for tag,f in [*a.groupby('day'),('all',a),('early',a[a.day<3]),('late',a[a.day>=3])]:
            op,co=f.weighted_opens.sum()/f.n.sum(),f.weighted_contacts.sum()/f.n.sum()
            assert abs(op+co-t.at[(k,str(tag)),'delta'])<1.e-13
            records.append(dict(model=k,period=str(tag),open_delta=op,contact_delta=co,
                           open_slots=f.open_slots.sum(),contact_slots=f.contact_slots.sum()))
        r={j:gap.loc[k,j]-old[j] for j in cols}
        assert abs(r['open_delta']+r['contact_delta']-t.at[(k,'gap'),'delta'])<1.e-13
        records.append(dict(model=k,period='gap',**r))
        m=t.loc[k]
        print(k,'positive D3 parts',int((m.loc[[f'd3_{j}' for j in range(5)],'delta']>1.e-14).sum()),
              'weighted all/late/gap',m.loc[['all','late','gap'],'weighted_delta'].mul(1.e6).round(2).tolist())
    out=pd.DataFrame(records)
    out.to_csv(folder/'direct_vs_v248.csv',index=False)
    print(out.pivot(index='model',columns='period',values='contact_delta')[['all','early','late','gap']].mul(1.e6).round(2))
    return out

if __name__=='__main__':
    report('v255/order.py',SPEC,OUT,NAMES,score)
    direct(OUT,NAMES)
