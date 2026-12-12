"""Control price competition within pCTR-matched, lexically comparable offers."""
from v186.context import ROOT,current,np,pd,trial,against,digest,write,torch
from v188.early import build,counts,CPP,OUT as EXP
OUT=EXP/'choice'
NAMES=['crowded','price','joint']
SPEC=dict(primary='crowded',anchor='V183 expensive',
    sources={str(f.relative_to(ROOT)):digest(f) for f in [CPP,ROOT/'v188/early.py',ROOT/'v186/context.py']},
    diagnostic='D0–2 only. All within-slate pairs of V183 top 16 with exactly one active endpoint. Pair logit controls V183 score, log pCTR, log age, log price and prior item view. Weight by action / IDCG divided by number of inactive controls. Each feature examined by the likelihood score and curvature. Rules rounded from exploratory early results, so early results are in-sample development.',
    support='Unseen positive-price items. Require a positive-price competitor in that slate and min/max pCTR >=.80 with both pCTR positive. Exclude V41 exact long-title matches. Content is V31 unique non-query modifiers. Require equal nonempty sets, containment with at least two common words, or at least two shared words covering half of each set.',
    rule='Crowded subtracts .35 in presence of at least two matching offers at the same price. Price adds .09 for any dearer offer and subtracts .13 when at least two non-nested matching offers are cheaper. Joint sums both. Coefficients fixed before D3 and D4.',
    gate='Positive early, D3 with at least three winning folds, D4, all, late and weighted all/late over V183. Review direct contacts, history masks and temporal gap before any release. Historical dates reused.')
def shifts(p):
    # Codes 1..4 exclude the V41 exact family. Code 4 also excludes nested pairs.
    crowded=-.35*(p[:,1:5,1,:].sum(axis=(1,2))>=2)
    price=.09*(p[:,1:5,2,:].sum(axis=(1,2))>=1)-.13*(p[:,4,0,:].sum(axis=1)>=2)
    return dict(crowded=crowded,price=price,joint=crowded+price)
class Check:
    def __init__(self):
        self.kernel=build()
    def __call__(self,b,a,z):
        base=current(b,a,z)[0]
        d=shifts(counts(b,a,self.kernel))
        write(OUT/f'coverage_{b.d.name}.json',{k:dict(rows=int((v!=0).sum()),queries=int(np.logical_or.reduceat(v!=0,b.starts).sum())) for k,v in d.items()})
        return {k:base+v for k,v in d.items()}
if __name__=='__main__':
    torch.set_num_threads(1)
    trial('v188/choice.py',SPEC,OUT,Check(),NAMES)
    against(OUT,NAMES)
