"""Hierarchical choice residual. Compare a group's predicted value to its members' combined value."""
from v207.boost import MODES,SEEDS,get
from v203.check import anchor,zscore,paired,cold,rerank,np,pd,ROOT,trial,write,digest,PreparedNDCG
from v209.combine import middle
OUT=ROOT/'results_v207/nested'
NAMES=[*MODES,'pooled','inside','flat']
SPEC=dict(primary='pooled',anchor='V201 follow',
    source={f:digest(ROOT/f) for f in ['v207/boost.py','v207/groups.py','v203/check.py','v209/combine.py']},
    training='Chronological D0→1, D0–1→2, D0–2→3,4, gap D0→4. D0 unchanged. Only training displays with any action. Fit grouped multinomial cross-entropy on target mass / IDCG. Group alternatives by first word beyond query, by relative price and by common category history. Each starts with log pCTR sum. Separate per-offer model uses the same loss and rows.',
    rule='Compare log predicted mass for each group against logsumexp of predicted individual members. Center residual per display and subtract the expected offset over all offers. Clip at ±0.10 after multiplying by 0.10. Average across groupings. Sort the V201 first ten or only positions 4-10, without changing membership. Flat local score as control.',
    gate='D1–2 and both D3/D4 positive, at least three D3 parts, positive normal and weighted all and late and D0→D4. Inspect direct contact and stability. Dates reused.')
def effects(b,h,day):
    code,individual=get('row',h,day)
    np.testing.assert_array_equal(code,np.arange(len(b.d.rows)))
    shifts={}
    for mode in MODES:
        ids,nests=get(mode,h,day)
        assert len(ids)==len(code)
        group=np.empty(len(nests),dtype=b.d.group.dtype);group[ids]=b.d.group
        np.testing.assert_array_equal(group[ids],b.d.group)
        direct=np.stack([np.log(np.bincount(ids,weights=np.exp(x))) for x in individual.T],axis=1)
        error=(nests-direct)[ids]
        center=np.repeat(np.add.reduceat(error,b.starts,axis=0)/b.sizes[:,None],b.sizes,axis=0)
        shifts[mode]=np.clip(.10*(error-center).mean(1),-.10,.10)
    shifts['pooled']=np.mean(list(shifts.values()),axis=0)
    shifts['inside']=shifts['pooled']
    shifts['flat']=.04*zscore(b,individual.mean(1))
    return shifts
def execute(b,s,h):
    day=int(b.d.name)
    if not day:return {k:s.copy() for k in NAMES}
    fx=effects(b,h,day)
    return {k:(middle if k=='inside' else rerank)(b,s,x) for k,x in fx.items()}
if __name__=='__main__':
    trial('v207/nested.py',SPEC,OUT,lambda b,a,z:execute(b,anchor(b,a,z),min(3,int(b.d.name))),NAMES)
    paired(OUT,NAMES)
    cold(OUT,lambda b,a,s:execute(b,s,1))
