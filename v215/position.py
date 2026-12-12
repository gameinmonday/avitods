"""A frozen three-seed V203 correction before or after the recent deterministic permutations."""
from v210.against import anchor,zscore,paired,cold,rerank,np,pd,ROOT,trial,write,digest,PreparedNDCG,verify,ordered,middle
from v203.check import reference
from v203.blend import net,SEEDS
from v209.combine import apply,offsets,changes
from v200.evaluate import source
OUT=ROOT/'results_v215/placement'
NAMES=['after','before','parallel','between']
SPEC=dict(primary='after',anchor='V209 joint',seeds=SEEDS,
    source={f:digest(ROOT/f) for f in ['v203/blend.py','v203/model.py','v203/train.py','v209/combine.py','v210/against.py']},
    motivation='Averaged V203 middle improved V201 on all four applicable dates and the gap. Reuse the same weight .04 in the same position band. D0 unchanged. Reused dates.',
    gate='Positive D1 and D2, D3 incl. three parts, D4, weighted and normal totals, D0→4. Check actions and stress. No search over coefficients.')
def combine(b,s,cat,price,delta):
    v204=ordered(b,s,rerank(b,s,cat))
    base=ordered(b,v204,middle(b,v204,price))
    first=ordered(b,s,middle(b,s,delta))
    initial=ordered(b,first,rerank(b,first,cat))
    mid=ordered(b,v204,middle(b,v204,delta))
    return dict(after=middle(b,base,delta),before=middle(b,initial,price),parallel=middle(b,v204,price+delta),between=middle(b,mid,price))
def score(b,a,s,gap=False):
    day=int(b.d.name)
    cat=offsets(b,a,gap)['directed']
    price=changes(b,a)['combined']
    v204=ordered(b,s,rerank(b,s,cat))
    base=ordered(b,v204,middle(b,v204,price))
    if not gap:verify(b,base,ROOT/'results_v209/combined','joint')
    if day==0:return {k:base.copy() for k in NAMES}
    x=net('edge',SEEDS,1 if gap else min(day,3),day)[:,0]
    delta=.04*zscore(b,x)
    if not gap:verify(b,middle(b,s,delta),ROOT/'results_v203/averaged','middle')
    return combine(b,s,cat,price,delta)
def gap(b,a,ref):
    _,_,base,*_=source('gap')
    return score(b,a,reference(b,a,base),True)
if __name__=='__main__':
    trial('v215/position.py',SPEC,OUT,lambda b,a,z:score(b,a,anchor(b,a,z)),NAMES)
    paired(OUT,NAMES)
    cold(OUT,gap)
