"""Additional availability signal when another search found the same currently unseen listing."""
from v42.returning import ROOT,np,experiment
from v45.catalog import variants as prior
from v46.protect import against45
from v58.reach import build,OUT as REACH,SPEC as LAST
OUT=ROOT/'results_v59/rediscovery'
SPEC={'primary':'available','schedule':LAST['schedule'],
 'motivation':'V58 geographic penalty was negative on all four active dates. Retrospective D1–2 analysis found 830 normalized gain on listings with past appearances and no previous views, vs 771 expected. Strongest relative gain for the cheapest fifth and for <=3 other locations. Another exposure could be a search quality indicator even if the old search location was different.',
 'scale':'Constant .085 for newly observed listings with archived support, softly decrease above three locations. Controls condition on price and isolate exact sign reversal of V58 elsewhere. All prior experiments used the same dates.',
 'acceptance':'Positive early, D3 and D4, >=3 D3 folds improved, raw and shifted pooled and late positive vs V45.'}
def signal(b,a):
    part='test' if b.d.name=='test' else 'train'
    if not (REACH/f'{part}.npy').exists():build(part)
    out,local=np.load(REACH/f'{part}.npy',mmap_mode='r')[b.d.rows].T.astype(float)
    unseen=(a[:,8]==0)
    support=((out+local)>0)*unseen/np.sqrt(1+np.maximum(out-3.,0.))
    value=np.interp(a[:,23],[0,.2,.5,.75,1],[1.42,1.38,1.,.38,.4])
    reverse=.12*np.where(unseen,1.,.35)*np.sqrt(out/(out+3.))*(1.-.65*local)
    return dict(available=.085*support,affordable=.085*value*support,reverse=reverse)
def variants(b,a,base):
    z=prior(b,a,base)['catalog']
    return {k:z+x for k,x in signal(b,a).items()}
if __name__=='__main__':
    experiment('v59/rediscovery.py',SPEC,variants,OUT)
    against45(OUT,['available','affordable','reverse'])
