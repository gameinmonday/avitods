"""One vote per DeepSets family, decided by multiple trained networks. Never add a ninth vote."""
from copy import copy
from v82.protect import ROOT,baseline,write,changes,np,evaluate
from v67.vote import swap
from v89.rebuild import data as price,COL
from v94.rebuild import data as text
from v92.rebuild import branch
from v90.rebuild import data as utility
OUT=ROOT/'results_v97/committee'
NAMES=['majority','paired','mean']
SPEC={'primary':'majority','idea':'V89 and V94 helped as single vote modifications on different dates. Compress the original, price-conditioned and token-conditioned DeepSets into a single pairwise majority ballot. Original score and 7 other votes unchanged.',
      'controls':'Majority using original, paired seed correction for price grouping and single word correction. Average standardized logits across six OOF DeepSets ensembles (original twice with different seeds, price twice, utility and title).',
      'gate':'Positive early and D3 >=3/5, D4 and pooled overall and late including weighted vs V81. Reused dates. No changes to mixture.'}
def variants(b,a,base,v):
    z,p=baseline(b,a,base,v)
    w=z+changes(b.d.group,a)[0]['two_days']
    x=copy(b);x.d=copy(b.d);x.d.raw=b.d.raw.copy()
    def decide(score):
        x.d.raw[:,COL]=score
        return swap(x,b.v12,[p.mean(0)],1)
    orig=b.d.raw[:,COL].copy()
    prior=decide(orig)
    price0=price(b.d)[0].astype(float);word=text(b.d)[0].astype(float)
    price1=branch(b.d,'price').astype(float);base1=branch(b.d,'original').astype(float)
    aux=utility(b.d)[0].astype(float)
    ref=np.repeat(b.order[b.starts+np.minimum(9,b.sizes-1)],b.sizes)
    def consensus(*xs):
        # V67 compares each candidate only to rank ten, so a binary indicator
        # relative to that anchor exactly represents each pairwise majority.
        flag=sum((s>s[ref]).astype(np.int16) for s in xs)>=2
        return w+(decide(flag)-prior)
    np.testing.assert_array_equal(consensus(orig,orig,orig),w)
    paired=orig+.5*((price0-orig)+(price1-base1))
    return dict(v67=z,v81=w,majority=consensus(orig,price0,word),paired=consensus(orig,paired,word),
                mean=w+(decide((orig+price0+word+price1+base1+aux)/6)-prior))
if __name__=='__main__':evaluate('v97/committee.py',SPEC,variants,OUT,NAMES)
