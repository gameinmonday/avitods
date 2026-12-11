"""Retain earlier item-level repeat evidence when another very similar search follows."""
import numpy as np
from v33.exposure import ROOT,run
from v20.recent import previous,correction
from v21.fatigue import additions
OUT=ROOT/'results_v37/memory'
SPEC={'primary':'memory','idea':'The latest observation can reset all V21 penalties if the whole list repeats. Keep part of an earlier partial-overlap adjustment through short near-duplicate reloads.',
      'history':'Follow strictly earlier same-day V20 pointers up to five links, same nonzero history size and consistent category evidence. At most 10 min additional time. Never read target or model prediction of another search.',
      'control':'Earlier partial-overlap strength extended to any repeat if it exceeds current V21 strength by enough. Further diagnostic: add a small penalty for multiple earlier actions in a partial slate.',
      'decision':'Positive on D3 and D4 vs V30, >=3/5 positive D3 folds, D0-2, pooled and V11-weighted late positive.'}
def variants(b,a,base):
    prev,valid,dt=previous(b,a)
    history=(a[:,7]>0)&(a[:,8]==0)
    consistent=(a[:,9]==a[prev,9])&(np.nan_to_num(a[:,13])==np.nan_to_num(a[prev,13]))
    ok=history&valid&consistent
    current=additions(a,prev,valid,correction(b,a,prev,valid,dt))[2]
    share=np.repeat(np.add.reduceat(valid.astype(int),b.starts)/b.sizes,b.sizes)
    pos=np.flatnonzero(ok)
    past=prev[pos]
    lag=dt[pos]
    strongest=current.copy()
    depth=np.zeros(len(a))
    for step in range(1,6):
        use=ok[past]&(lag<600)
        pos=pos[use];past=past[use];lag=lag[use]
        if not len(pos):break
        strength=.82*np.exp(-lag/420)
        strongest[pos]=np.minimum(strongest[pos],strength*current[past])
        depth[pos]+=np.exp(-lag/360)
        lag+=dt[past]
        past=prev[past]
    gap=strongest-current
    return dict(memory=.72*gap*np.interp(share,[0,.7,.94,1],[0,0,.8,1]),all_links=.55*gap,
                multiple=.22*np.minimum(1.5,depth)*current)
if __name__=='__main__':run('v37/memory.py',SPEC,variants,OUT)
