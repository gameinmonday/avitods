"""Check the stability of V40 when item-level evidence is old."""
from v42.returning import experiment,implicit,ROOT,np
OUT=ROOT/'results_v43/expiry'
SPEC={'primary':'expiry','design':'V40 late historical sensitivity crossed zero when recent views were hidden. Keep V40 only for searches containing at least one listing with a known recent view. Decay linearly 24–72h by age of most recent viewed candidate.',
      'controls':'Hard switch at 48h, and remove source evidence only above 48h while preserving other terms.',
      'interpretation':'Exploratory, inspired by the V40 two-date stress test. Check D0-2 first. No day-specific tuning.',
      'gate':'Both D3 and D4, weighted late, overall and early improvements and 3/5 folds.'}
def variants(b,a,base):
    old=implicit(b,a,base)['implicit']
    age=np.where(a[:,8]>0,a[:,10],np.inf)
    recent=np.repeat(np.minimum.reduceat(age,b.starts),b.sizes)
    damp=np.interp(recent,[24,72],[1.,0.])
    clipped=a.copy()
    clipped[age>48,8]=0.
    update=implicit(b,clipped,base)['implicit']
    return dict(expiry=(damp-1)*old,switch=-(recent>48).astype(float)*old,restrict=update-old)
if __name__=='__main__':experiment('v43/expiry.py',SPEC,variants,OUT)
