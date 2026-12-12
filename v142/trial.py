"""Keep the magnitudes fixed and evaluate their combination against each parent."""
from v138.cache import ROOT,trial,write,digest,pd,np
from v118.skip import adjustment
from v142.add import NAMES,text_delta
from v134.grammar import OUT as ROLE,changes as grammatical
from v140.preposition import OUT as CODE,changes as preposition
from v79.stress import original
from v27.uncertainty import ci
OUT=ROOT/'results_v142/combined'
SPEC=dict(primary='licensed',anchor='V109 veto',second='V118 intermittent',sources={p:digest(ROOT/p) for p in ['v118/skip.py','v134/grammar.py','v140/preposition.py','v142/add.py']},
    hypothesis='Return-after-a-gap and accessory corrections use different evidence. Each helped on different dates. Apply the V140 licensed case check to V118. Controls use V134 strict or V140 purpose. All underlying changes retain their original magnitude. No clipping or new fitted parameters.',
    gate='Pooled early, D3 with at least 3 parts, D4, late, total, weighted late and total positive vs V109. Check direct contacts and parent V118, and require late stress and temporal gap vs V109. Previously inspected dates and many comparisons.')
def scoring(b,a,z):
    role=np.load(ROLE/'train.npy',mmap_mode='r')[b.d.rows]
    code=np.load(CODE/'train.npy',mmap_mode='r')[b.d.rows]
    d=text_delta(b,a,role,code)
    other=preposition(b,a)
    for k in ('licensed','purpose'):np.testing.assert_array_equal(d[k],other[k])
    np.testing.assert_array_equal(d['strict'],grammatical(b,a)['strict'])
    h=adjustment(b,a)
    write(OUT/f'coverage_{b.d.name}.json',{k:dict(rows=int((x!=0).sum()),queries=int(np.logical_or.reduceat(x!=0,b.starts).sum()),overlap=int(((h!=0)&(x!=0)).sum())) for k,x in d.items()})
    return {k:z+h+x for k,x in d.items()}
def compare():
    old=original().set_index('query_index')
    f=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    for folder,keys in [('results_v118/chain',['intermittent']),('results_v134/grammar',['strict']),('results_v140/preposition',['licensed','purpose'])]:
        q=pd.read_csv(ROOT/folder/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
        for k in keys:f['parent_'+k]=q.loc[f.query_index,k].to_numpy()
    f['component']=old.loc[f.query_index,'component'].to_numpy()
    rows=[]
    for p,x in [*f.groupby('day'),('all',f),('early',f[f.day<3]),('late',f[f.day>=3]),('contacts',f[f.n_contacts>0])]:
        labels=pd.MultiIndex.from_frame(x[['day','component']])
        for k in NAMES:
            for ref in ['v109','parent_intermittent','parent_'+k,'blend99','v3']:
                diff=(x[k]-x[ref]).to_numpy()
                c=ci(diff,np.ones(len(x)),labels)
                w=ci(diff,x.pooled_odds.clip(.2,5.).to_numpy(),labels)
                rows.append(dict(period=p,name=k,ref=ref,n=len(x),candidate=x[k].mean(),baseline=x[ref].mean(),delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],
                      weighted_delta=w['mean'],wins=int((diff>1e-14).sum()),losses=int((diff< -1e-14).sum())))
    pd.DataFrame(rows).to_csv(OUT/'paired.csv',index=False)
if __name__=='__main__':
    trial('v142/trial.py',SPEC,OUT,scoring,NAMES)
    compare()
