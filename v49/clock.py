"""Sensitivity to the common lower bound of listing age minus elapsed time since a historical view."""
from v42.returning import np,ROOT,experiment,write
from v45.catalog import variants as catalog
from v46.protect import against45
from v30.fresh import signals
OUT=ROOT/'results_v49/clock'
SPEC={'primary':'offset','idea':'The smallest age is just above three hours in both files. All available historical item views are at least three hours younger than recorded listing age. The cause is not documented. Test a three-hour shift only for V30 availability and time decay. Diagnostic comparisons separate onset and very young listings.',
      'development':'Inspection of unlabeled minima across all dates; not evidence of a specific clock or time zone.',
      'acceptance':'D0-2 average, D3 (>=3/5), D4, pooled raw and weighted late positive vs V45. Report eligibility and contacts.'}
def audit():
    rows=[]
    for part in ['train','test']:
        x=np.load(ROOT/f'cache/X_{part}.npy',mmap_mode='r')
        days=np.load(ROOT/f'cache/day_{part}.npy',mmap_mode='r')
        for d in np.unique(days):
            a=x[days==d];age=a[:,2].astype(float)*86400
            seen=(a[:,8]>0)&np.isfinite(a[:,10])
            gap=age[seen]-a[seen,10].astype(float)*3600
            rows.append(dict(split=part,day=int(d),rows=len(age),seen=int(seen.sum()),min_age_seconds=age.min(),
                min_difference_seconds=gap.min(),under_3h=int((gap<10800).sum()),age_under_3h=int((age<10800).sum())))
    write(OUT/'bounds.json',dict(seen=sum(r['seen'] for r in rows),under_3h=sum(r['under_3h'] for r in rows),days=rows))
def variants(b,a,base):
    cat=catalog(b,a,base)['catalog'].astype(float)
    prior=signals(a)['fresh']
    now=a.copy()
    now[:,2]=np.maximum(a[:,2]-.125,0.)
    aligned=signals(now)['fresh']
    bridge=np.where(prior<=0,aligned,0.)
    burst=aligned*np.clip(1.-now[:,2].astype(float)*24/6.,0.,1.)*.75
    return dict(offset=cat+aligned-prior,onset=cat+bridge,first_hours=cat+burst)
if __name__=='__main__':
    audit()
    experiment('v49/clock.py',SPEC,variants,OUT)
    against45(OUT,['offset','onset','first_hours'])
