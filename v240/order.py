"""Historical price and contextualized pCTR quartiles from lexical nearest neighbors."""
from v233.base import ROOT,current,trial,paired,cold,write,digest,np,pd
from v240.build import read
from v240.rules import changes,order,NAMES
from v240.screen import directions
OUT=ROOT/'results_v240/order'
SPEC=dict(primary='demand',anchor='V225 memory',
    sources={p:digest(ROOT/p) for p in ['v233/base.py','v240/peers.cpp','v240/build.py','v240/features.py','v240/early.py','v240/screen.py','v240/rules.py','results_v240/early/screen_summary.csv']},
    data='Latest positive-price listing snapshots before the prediction date, excluding the target listing from the neighbor set. Average the logits per listing on the latest date at the chosen price. D0 uses the opposite query-text fold, D1 D0, D2 D0-1, D3 and D4 D0-2, gap D0, test D0-4. No targets in archive.',
    model='Retrieve up to 48 postings for each of three rarest title words in the same category, keep at most 24 other listings with two shared words or an exact one-word match and IDF cosine >=0.40. pCTR expressed as logit minus the mean logit within each historical or current display.',
    development='D0–2 only. The lowest price quartile scored more normalized gain than expected on each day and the highest one less. Signed adjacent near-tie gains aligned with both directions on every date among the strongest pCTR quartile. Early fixed .10 screen found +153e-6 for demand, +134e-6 for bargain and +126e-6 for discount. All three positive each early date. Full membership changes hurt aggregate NDCG. Three week-day slices and all subsequent evaluations reuse historical dates.',
    rule='At least five retrieved neighbors, positive price, no previous views. If relative pCTR exceeds at least three quarters of historical peers, add .10 for the bottom price quartile and subtract .10 for the top price quartile. Count ties at half. Sort V225 places 2–10 by adjusted scores.',
    controls='bargain only promotes the cheaper, rich only demotes the expensive in this group. discount adds .10 to unseen offers whose log price is over one below the median of neighbors and reorders 1–10. All candidates preserve the V225 top-ten membership.',
    gate='Relative to V225 require D0–2 pooled, D3 with 3/5 positive parts, D4, late, all, weighted late/all and D0 to D4. Inspect direct actions and missing histories before selecting. Reused dates.')
def score(b,a,s,gap=False):
    key='gap' if gap else str(b.d.name)
    x=read(key)
    assert len(x)==len(s)
    terms=changes(a,x)
    sanity=directions(b,a,x)
    for k in NAMES:np.testing.assert_array_equal(terms[k],.1*sanity[k])
    pred=order(b,s,terms)
    original=order(b,s,dict(ten=np.zeros(len(s))))['ten']
    summary={}
    for k,p in pred.items():
        changed=p!=original
        summary[k]=dict(queries=int(np.logical_or.reduceat(changed,b.starts).sum()),
            positions=int(changed.sum()),winners=int(((original==0)&changed).sum()),rows=int((terms[k]!=0).sum()))
    write(OUT/f'coverage_{key}.json',summary)
    return pred
def direct(folder,names):
    t=pd.read_csv(folder/'vs_v225.csv',float_precision='round_trip').set_index(['model','period'])
    a=pd.read_csv(folder/'actions_vs_v225.csv',float_precision='round_trip')
    rows=[]
    for k in names:
        v=a[a.name==k]
        for tag,u in [*v.groupby('day'),('all',v),('late',v[v.day>=3]),('early',v[v.day<3])]:
            op,co=u.weighted_opens.sum()/u.n.sum(),u.weighted_contacts.sum()/u.n.sum()
            assert abs(op+co-t.at[(k,str(tag)),'delta'])<1.e-13
            rows.append(dict(period=str(tag),model=k,n=u.n.sum(),open_delta=op,contact_delta=co,open_slots=u.open_slots.sum(),contact_slots=u.contact_slots.sum()))
        r=t.loc[k]
        print(k,'weighted all/late x 1e6',r.loc[['all','late'],'weighted_delta'].mul(1.e6).round(2).tolist(),
              'positive D3 parts',int((r.loc[[f'd3_{j}' for j in range(5)],'delta']>1.e-14).sum()),flush=True)
    table=pd.DataFrame(rows)
    table.to_csv(folder/'direct_vs_v225.csv',index=False)
    print(table.query('period=="all"').to_string(index=False),flush=True)
if __name__=='__main__':
    trial('v240/order.py',SPEC,OUT,lambda b,a,z:score(b,a,current(b,a,z)),NAMES)
    paired(OUT,NAMES)
    direct(OUT,NAMES)
    cold(OUT,lambda b,a,s:score(b,a,s,True))
