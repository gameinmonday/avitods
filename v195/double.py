"""Re-estimate an offer's prominence on only overlapping, stable items in two displays."""
from v194.common import evaluate,digest
from v195.drift import ROOT,np,metrics,OUT
NAMES=['persistent','promotion','innovation']
SPEC=dict(primary=NAMES[0],controls=NAMES[1:],anchor='V183 expensive',
          sources={p:digest(ROOT/p) for p in ('v186/context.py','v194/common.py','v195/drift.py','v195/early.py','v20/recent.py','v118/trajectory.py')},
          development='D0–2 top 16 only. Unseen listings in the upper fifth both times on matching queries got 347.45 normalized target mass vs 372.53 expected. Daily residuals −13.87, −9.39, −1.81. 204 diagnostics including many correlated bins.',
          hypothesis='If a search in the same words is repeated, persistent prominence among exactly the same offers can indicate that the searcher has already passed these offers over. Movement of pCTR due to the other competitors entering or leaving is controlled by calculating both ranks on the exact same set of matched peers.',
          link='V118 within-date earlier exposure proxy, 2..1800 seconds, require at least four stable common offers, no common age contradictions. For each of these offers require identical price, location and three view counts. No inferred identity. Only unseen offers receive a score delta.',
          rule='Same query, both percentile ranks among common peers >=.8, −.12. Control 1: newly entering that group after 30s delay, −.18. Control 2: repeated query but <90% overlap, shrink logit movement relative to median shift across shared offers by −.15*clip(residual/.1,−1,1).',
          gate='Positive D0–2 aggregate, D3 with 3 of 5 positive groups, D4, late, total and both weighted summaries vs V183. Inspect direct contact, D0→4 and censored histories. Historical dates reused.')
def changes(b,a,pointers=None,item=None,query=None):
    d=metrics(b,a,pointers,item,query)
    def fill(x):
        v=np.zeros(len(a))
        v[d['pos']]=x*(~d['seen'])
        return v
    now=d['rank']>=.8
    then=d['then']>=.8
    same=d['repeat']
    return dict(persistent=fill(-.12*(same&now&then)),
                promotion=fill(-.18*(now&~then&(d['delay']>=30.))),
                innovation=fill(-.15*np.clip(d['residual']/.1,-1,1)*(same&(d['fraction']<.9))))
if __name__=='__main__':evaluate('v195/double.py',SPEC,OUT,changes,NAMES)
