"""Calculate how rare a rediscovered listing is relative to the rest of the displayed inventory."""
from v61.age import experiment,ROOT,write,np,against59
from v59.rediscovery import signal
from v58.reach import OUT as HISTORY
OUT=ROOT/'results_v63/scarcity'
SPEC={'primary':'scarce','motivation':'When most candidates have already appeared, archive support should be less discriminating. Rare reappearances may supply more evidence. Calculate a per-item leave-one-out coverage estimate, then modulate V59. Check size/age dependence and a complementary crowded-market hypothesis.',
      'calculation':'One prior appearance and nine missing pseudo-observations. Scale V59 by square-root of .10/coverage clipped to .55..1.50. Within-age variant split at 30 days. Negative control reverses scaling.',
      'gate':'Positive D1–2, D3 with 3+ folds, D4, pooled and weighted aggregate and late.'}
def variants(b,a,base,v):
    offer=signal(b,a)['affordable']
    part='test' if b.d.name=='test' else 'train'
    present=np.any(np.load(HISTORY/f'{part}.npy',mmap_mode='r')[b.d.rows]>0,axis=1)
    def factor(candidate):
        mask=candidate&present
        def others(x):
            x=x.astype(float)
            return np.repeat(np.add.reduceat(x,b.starts),b.sizes)-x
        fraction=(1.+others(mask))/(10.+others(candidate))
        return np.clip(np.sqrt(.1/fraction),.55,1.5)
    scarcity=factor(np.ones(len(a),bool))
    young=a[:,2]<30.
    conditioned=np.where(young,factor(young),factor(~young))
    return dict(scarce=v+offer*scarcity,by_age=v+offer*conditioned,crowded=v+offer*(2.-scarcity))
if __name__=='__main__':
    experiment('v63/scarcity.py',SPEC,variants,OUT)
    against59(OUT,['scarce','by_age','crowded'])
