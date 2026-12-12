"""Restrict short-title price changes to a minimum-price alternative with evidence of interest."""
from unittest.mock import patch
from v205 import coupled
from v205.coupled import current,against,trial,ROOT,np,pd,write,digest,verify,PRIOR,codes,rerank
from v208.early import support,visible
OUT=ROOT/'results_v208/witness'
NAMES=['visible','direct','both','corrective']
SPEC=dict(primary='visible',anchor='V201 follow',
    sources={p:digest(ROOT/p) for p in ('v205/coupled.py','v208/early.py','v199/middle.py','v201/sequence.py','results_v208/early/daily.csv')},
    motivation='If the cheapest alternative is barely relevant to the query, treating that offer as a price anchor can lead to spurious comparisons. V205 guard was sensitive to the cold history masks. The two diagnostics use the V201 top ten and the raw pCTR ordering. No new numerical thresholds.',
    development='Exploratory analysis on D0–2 only in v208.early. Use the same price shifts as V199 without changing their size or sign. Both V205 and previous analyses used these dates.',
    rule='Preserve V201 top position and top-ten membership. Apply V199 middle only if an item at the comparison price is in the V201 ten. Evaluate the rule again under every censored history, preserving the incumbent V201 ranking for that history.',
    controls='direct requires some minimum-price item to have at least the candidate pCTR. both requires the two checks to pass at group level, potentially by different tied listings. Corrective is an additional exploratory control suggested by the D0–2 diagnostic before evaluation. Apply the moderate bonus when the cheapest item has at least as high a pCTR (+18.93 versus -0.06 normalized gain residual). Apply the high-price penalty when the cheaper item has lower pCTR (-13.33 residual and negative on each early date).',
    gate='Relative to V201 require positive D0–2 pooled, D3 including three of its parts, D4, late, all, weighted late/all, full and masked D0→4 transfer, and masked late. Check direct contacts separately.')
def candidates(b,base,d):
    seen,discount,middle,code,low,compares,best=d
    prior=base+seen
    ref=rerank(b,prior,discount)
    heard=visible(code,low,ref)
    keep=(ref==0)|(ref<=-10)
    tier=np.where(ref==0,0,np.where(ref>-10,1,2))
    rank=np.arange(len(base))-np.repeat(b.starts,b.sizes)
    def change(mask):
        target=prior+np.where(keep,0.,discount+middle*mask)
        order=np.lexsort((b.d.item,-target,tier,b.d.group))
        result=np.empty_like(target)
        result[order]=-rank
        np.testing.assert_array_equal(result[keep],ref[keep])
        return result
    return ref,dict(visible=change(heard),direct=change(compares),both=change(heard&compares),
                    corrective=change(np.where(middle>0,compares,~compares)))
def score(b,a,z):
    s=current(b,a,z)[0]
    d=support(b,a,codes()[b.d.rows])
    ref,result=candidates(b,s,d)
    verify(b,ref,PRIOR,'follow')
    # The V205 guard must be recovered if both restrictions pass everywhere.
    forced=(*d[:4],np.ones(len(s),bool),np.ones(len(s),bool),d[-1])
    v205=candidates(b,s,forced)[1]['direct']
    verify(b,v205,coupled.OUT,'guard')
    write(OUT/f'coverage_{b.d.name}.json',{k:dict(rows=int((v!=ref).sum()),queries=int(np.logical_or.reduceat(v!=ref,b.starts).sum())) for k,v in result.items()})
    return result
if __name__=='__main__':
    trial('v208/witness.py',SPEC,OUT,score,NAMES)
    against(OUT,NAMES)
    with patch.multiple(coupled,OUT=OUT,NAMES=NAMES):coupled.paired()
