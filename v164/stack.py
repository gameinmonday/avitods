"""Evaluate additivity of the individually scarce repeat-view and apparel mismatch corrections."""
from v164.context import current,against,trial,ROOT,np,pd,write,digest
from v162.trial import calc,OUT as AUD
from v161.vintage import changes
from v151.context import against as against150
OUT=ROOT/'results_v164/stack'
NAMES=['combined','fashion','multiple']
SPEC=dict(primary='combined',anchor='V161 repeated',source={p:digest(ROOT/p) for p in ['v161/vintage.py','v162/trial.py','v162/parse.py','v164/context.py']},
   hypothesis='Check how often the independent repeat-view and apparel mismatch rules change the same search, and whether more corroboration helps.',
   controls='Only categories 27 and 29, or at least two compatible choices. Prior coefficient and grammar remain unchanged.',
   gate='Require improvement against V161 on early, D3 including 3/5 groups, D4, all, late and weighted all and late. Both V161 and V162 already tested on these dates. Rare ties count as ties.')
def score(b,a,z):
    base=current(b,a,z)[0]
    delta=calc(b,a)['conflict']
    raw=np.load(AUD/'train.npy',mmap_mode='r')[b.d.rows]
    n=np.repeat(np.add.reduceat(((raw&8)>0).astype(int),b.starts),b.sizes)
    seen=changes(a)['repeated']!=0
    assert not (seen&(delta!=0)).any()
    overlap=np.logical_or.reduceat(seen,b.starts)&np.logical_or.reduceat(delta!=0,b.starts)
    d=dict(combined=delta,fashion=delta*np.isin(a[:,3],[27,29]),multiple=delta*(n>=2))
    write(OUT/f'coverage_{b.d.name}.json',dict(overlap=int(overlap.sum()),rows={k:int(np.count_nonzero(v)) for k,v in d.items()}))
    return {k:base+v for k,v in d.items()}
if __name__=='__main__':
    trial('v164/stack.py',SPEC,OUT,score,NAMES)
    against150(OUT,NAMES)
    against(OUT,NAMES)
