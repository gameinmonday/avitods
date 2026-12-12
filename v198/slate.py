"""Preserve V183 membership exactly and apply the three deterministic V187 orderings inside it."""
from v186.context import current,against,trial,ROOT,np,pd,write,digest
from v187.permuted import changes
from v197.cache import codes
OUT=ROOT/'results_v198/slate'
NAMES=['reordered','measure','stems']
SPEC=dict(primary='reordered',anchor='V183 expensive',
    sources={p:digest(ROOT/p) for p in ('v186/context.py','v187/units.py','v187/permuted.py','v197/audit.py','v197/cache.py')},
    motivation='Every V187 variant sacrifices direct contact gain in exchanges at the 10/11 cutoff on D0–2 pooled. For reordered, losses on two of three early dates at this edge and positive net first place effect. The cold D4 reversal was also traced to this edge. The cold period is a reused diagnostic, not independent validation.',
    rule='Freeze the membership of the first ten under V183, including the original order of all positions after 10. Sort only the incumbent ten by their continuous V183 score with the corresponding V187 penalty. Preserve the lexical item tie break. Short queries retain all members.',
    gate='Positive D0–2, D3 with 3/5 groups, D4, late, all, weighted aggregate and late vs V183. Check D0-only transfer, direct contact outcomes and sensitivity to missing histories before adopting. No tuning of the V187 penalty.')
def rerank(b,base,delta):
    assert base.shape==delta.shape==b.d.group.shape
    rank=np.arange(len(base))-np.repeat(b.starts,b.sizes)
    old=np.lexsort((b.d.item,-base,b.d.group))
    inside=np.empty(len(old),bool)
    inside[old]=rank<10
    scores=base+np.where(inside,delta,0.)
    new=np.lexsort((b.d.item,-scores,~inside,b.d.group))
    np.testing.assert_array_equal(new[rank>=10],old[rank>=10])
    assert inside[new[rank<10]].all()
    result=np.empty(len(base),float)
    result[new]=-rank
    return result
def options(b,a,x,base):
    d=changes(b,a,x)
    return {k:rerank(b,base,d[k]) for k in NAMES}
def score(b,a,z):
    return options(b,a,codes()[b.d.rows],current(b,a,z)[0])
if __name__=='__main__':
    trial('v198/slate.py',SPEC,OUT,score,NAMES)
    against(OUT,NAMES)
