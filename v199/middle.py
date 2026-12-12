"""Price signal for short identical titles, among listings V183/V198 leave unchanged."""
from v186.context import current,against,trial,ROOT,np,pd,write,digest,verify,original,ci
from v183.duplicate import WORDS
from v187.permuted import changes
from v197.cache import codes
from v198.slate import rerank,OUT as PREVIOUS
OUT=ROOT/'results_v199/middle'
NAMES=['middle','moderate','high','common']
SPEC=dict(primary='middle',anchor='V198 reordered',sources={p:digest(ROOT/p) for p in (
    'v187/units.py','v187/permuted.py','v198/slate.py','v199/evidence.py','results_v199/evidence/early.csv')},
    development='Exploratory groups in D0–2 only under V198. For short exact triples with positive prices, unseen above-minimum items up to twice the minimum achieved 185.79 vs 165.92 units of expected normalized gain inside the ten. Above twice the minimum 206.59 vs 222.95. At a single common price 4.39 vs 9.18. Respective signs are +, -, - on each of the three early dates.',
    rule='Titles with 3 or 4 words, at least two lexical anchors and no permutation variants in the display. For unseen items in groups with three or more listings and a positive minimum price, add .10 at prices above the minimum and at most twice it, or subtract .10 above twice the minimum. Preserve both the V198 penalty and V183 shortlist.',
    controls='moderate or high use only one side of the price rule. common instead applies the V183 -.40 when all prices are the same in these short title groups.',
    gate='Relative to V198 reordered require positive D0–2 pooled, D3 including at least 3 positive parts, D4, late, all, weighted late/all and D0 to D4. Check direct contacts before accepting. All dates reused.')
def terms(b,a,x):
    part='test' if b.d.name=='test' else 'train'
    w=np.load(WORDS/f'signatures_{part}.npy',mmap_mode='r')[b.d.rows,0]
    f=pd.DataFrame(dict(g=b.d.group,bag=x[:,1],seq=x[:,0],price=a[:,1]))
    gr=f.groupby(['g','bag'],sort=False)
    lo=gr.price.transform('min').to_numpy()
    hi=gr.price.transform('max').to_numpy()
    one=(x[:,1]!=0)&(gr.price.transform('size').to_numpy()>=3)&(gr.seq.transform('nunique').to_numpy()==1)
    take=one&(w==0)&(a[:,8]==0)&(lo>0)
    bonus=.10*(take&(a[:,1]>lo)&(a[:,1]<=2*lo))
    punish=-.10*(take&(a[:,1]>2*lo))
    common=-.40*(take&(lo==hi))
    old=changes(b,a,x)['reordered']
    assert not np.any((old!=0)&take)
    return old,dict(middle=bonus+punish,moderate=bonus,high=punish,common=common)
def options(b,a,x,base):
    old,effects=terms(b,a,x)
    return {k:rerank(b,base,old+d) for k,d in effects.items()}
def score(b,a,z):
    s=current(b,a,z)[0]
    old,effects=terms(b,a,codes()[b.d.rows])
    verify(b,rerank(b,s,old),PREVIOUS,'reordered')
    write(OUT/f'coverage_{b.d.name}.json',{k:dict(rows=int((v!=0).sum()),queries=int(np.logical_or.reduceat(v!=0,b.starts).sum())) for k,v in effects.items()})
    return {k:rerank(b,s,old+d) for k,d in effects.items()}
def paired():
    a=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    ref=pd.read_csv(PREVIOUS/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    a['v198']=ref.loc[a.query_index,'reordered'].to_numpy()
    a['component']=original().set_index('query_index').loc[a.query_index,'component'].to_numpy()
    rows=[]
    for d,f in [*a.groupby('day'),('all',a),('early',a[a.day<3]),('late',a[a.day>=3]),('contacts',a[a.n_contacts>0]),*[(f'd3_{i}',v) for i,v in a[a.day==3].groupby('fold')]]:
        groups=pd.MultiIndex.from_frame(f[['day','component']])
        for k in NAMES:
            delta=(f[k]-f.v198).to_numpy()
            c=ci(delta,np.ones(len(f)),groups)
            rows.append(dict(period=str(d),model=k,n=len(f),candidate=f[k].mean(),v198=f.v198.mean(),delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],
                        weighted_delta=np.average(delta,weights=f.pooled_odds.clip(.2,5.)),wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'vs_v198.csv',index=False)
    act=pd.read_csv(OUT/'actions.csv')
    base=pd.read_csv(PREVIOUS/'actions.csv')
    base=base[base.name=='reordered'].set_index('day')
    act=act[act.name.isin(NAMES)].copy()
    for col in ['weighted_opens','weighted_contacts','open_slots','contact_slots']:
        act[col]-=act.day.map(base[col])
    assert not act[['open_slots','contact_slots']].to_numpy().any()
    act.to_csv(OUT/'actions_vs_v198.csv',index=False)
    for k in NAMES:
        t=table[table.model==k].set_index('period')
        print(k,'vs V198 x 1e6',t.delta.mul(1e6).round(1).to_dict(),'weighted all/late',t.loc[['all','late'],'weighted_delta'].mul(1e6).round(1).tolist())
    print(act.drop(columns='day').groupby('name').sum().to_string())
if __name__=='__main__':
    trial('v199/middle.py',SPEC,OUT,score,NAMES)
    against(OUT,NAMES)
    paired()
