"""Past slate overlap based on increasing item ages within a calendar day. No labels or scores in features."""
import numpy as np
from v9.history_shift import keys
from v19.bench import ROOT,array

def previous(b,a):
    part='test' if b.d.name=='test' else 'train'
    day=np.load(ROOT/f'cache/day_{part}.npy',mmap_mode='r')[b.d.rows]
    item=keys(part)[b.d.rows]
    age=a[:,2].astype(float)
    i=np.arange(len(item))
    # Stable per-item clock. Equal-age ties caused by float32 quantisation are never ordered.
    idx=np.lexsort((age,item,day))
    change=np.r_[True,(item[idx[1:]]!=item[idx[:-1]])|(day[idx[1:]]!=day[idx[:-1]])|(age[idx[1:]]!=age[idx[:-1]])]
    last=np.maximum.accumulate(np.where(change,i,0))-1
    prev=np.empty_like(i);prev[idx]=idx[last]
    delta=(age-age[prev])*86400
    valid=(item==item[prev])&(day==day[prev])&(delta>0)&(delta<3600)&(a[:,7]==a[prev,7])
    valid[idx[last<0]]=False
    assert (b.d.group[prev[valid]]!=b.d.group[valid]).all()
    return prev,valid,delta

from v19.bench import run,OUT
OUT20=ROOT/'results_v20'
SPEC=dict(primary='recent',baseline='V15',early=[0,1,2],validation=[3,4],
          signal='Same day same item_id with strictly smaller item_age_days in the prior 3600 seconds. Require equal user_views_7d to reduce unrelated matches. Equality does not identify a buyer.',
          formula='-0.58 times interval and overlap factors. Max between 45s and 10min, attenuation below 30s and beyond 30min. Decrease action for heavily recycled lists. No labels or scores of other queries used.',
          diagnostics=['constant penalty for recent repeats as control','same weights restricted to partial overlap'],
          acceptance='positive pooled D0-2, positive D3 and >=3/5 folds, positive D4 and positive V11-weighted late days',
          scope='historical five days already used for other experiments')

def correction(b,a,prev,valid,delta):
    share=np.repeat(np.add.reduceat(valid.astype(int),b.starts)/b.sizes,b.sizes)
    time=np.interp(delta,[0,10,30,45,600,1200,1800,3600],[.15,.22,.75,1,1,.65,.38,.12])
    strength=np.interp(share,[0,.1,.25,.5,.75,.9,1],[.65,.85,1,1,.76,.53,0])
    return -.58*valid*time*strength

def adjustments(b):
    a=array(b)
    prev,valid,delta=previous(b,a)
    return valid,correction(b,a,prev,valid,delta)

def variants(b,base):
    valid,penalty=adjustments(b)
    return dict(recent=base+penalty,flat=base-.38*valid,partial=base-.38*(penalty<0))
if __name__=='__main__':
    run(__file__,OUT20/'recent',SPEC,variants)
