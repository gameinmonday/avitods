"""Measure title-frequency correction versus the amount and age of the historical inventory."""
from v42.returning import np,pd,ROOT,experiment,write
from v45.catalog import distinct,observe,take,effects,SPEC as catalog
from v46.protect import against45
OUT=ROOT/'results_v52/stability'
SPEC={'primary':'stable','motivation':'Historical V45 dates use 0, 1, 2, 3, 3 inventory days; competition uses 5 days and a three-day gap. Compare pressure from accidental matches in one archived day with recurring offers across multiple historical snapshots.',
 'rule':'Weight V45 by share of different inventory dates showing at least one matching title (excluding the current item). 0.45 to 1.15 times existing score. Diagnostic single-date averages and oldest-day-only inventory. No past actions or scores.',
 'schedule':catalog['history_days'],'gate':'D2, D3, D4, shifted late and pooled positive; D3 wins >=3 folds. Oldest-only is an intentionally severe stress test.'}
def prepare(part):
    h=observe('train')
    t=h if part=='train' else observe(part)
    pred=np.zeros((len(t['item']),3))
    last=None;coverage={}
    for day in (range(1,5) if part=='train' else ['test']):
        sel=np.flatnonzero(t['day']==day) if part=='train' else np.arange(len(pred))
        days=SPEC['schedule'][str(day)]
        if days!=last:
            snap=distinct(h,days);last=days
            separate=[distinct(h,[d]) for d in days]
        batch=take(t,sel)
        full=effects(snap,batch)[:,0].astype(float)
        daily=np.stack([effects(source,batch)[:,0] for source in separate]).astype(float)
        freq=np.mean(daily<0,axis=0)
        penalty=full*(.45+.70*freq) if len(days)>1 else full
        pred[sel]=np.column_stack([penalty,daily.mean(axis=0),daily[0]])
        coverage[str(day)]={'days':days,'rows':len(sel),'full_nonzero':int((full<0).sum()),
         'individual_date_matches':np.sum(daily<0,axis=1).tolist(),'matched_at_least_twice':int(((daily<0).sum(axis=0)>=2).sum())}
    OUT.mkdir(exist_ok=True,parents=True)
    np.save(OUT/f'{part}.npy',pred)
    write(OUT/f'coverage_{part}.json',coverage)
def variants(b,a,base):
    part='test' if b.d.name=='test' else 'train'
    p=OUT/f'{part}.npy'
    if not p.is_file():prepare(part)
    return dict(zip(['stable','daily_average','oldest'],np.load(p,mmap_mode='r')[b.d.rows].T))
if __name__=='__main__':
    experiment('v52/stability.py',SPEC,variants,OUT)
    against45(OUT,['stable','daily_average','oldest'])
    prepare('test')
