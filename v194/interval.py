"""Upper bounds on time to a subsequent click, using only pre-display view timestamps."""
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v194/interval'
def timing(b,a):
    # The current item has one latest timestamp even with multiple historical views.
    # Restrict to viewed items; compare against newer views of other items or log categories.
    n=len(a)
    shown=(a[:,8]>0)&np.isfinite(a[:,10])&(a[:,10]>=0)
    when=np.where(shown,np.rint(a[:,10].astype(float)*3600),-1)
    category=np.where((a[:,9]>0)&np.isfinite(a[:,12]),np.rint(a[:,12].astype(float)*3600),-1)
    newer=np.full((n,3),np.inf)
    older=np.full(n,np.inf)
    for q in np.flatnonzero(np.logical_or.reduceat(shown,b.starts)):
        cols=b.starts[q]+np.arange(b.sizes[q])
        prev=cols[shown[cols]]
        diff=when[prev,None]-when[prev]
        newer[prev,0]=np.where(diff>0,diff,np.inf).min(1)
        older[prev]=np.where(diff<0,-diff,np.inf).min(1)
        d=when[prev,None]-category[cols]
        newer[prev,1]=np.where((d>0)&(category[cols]>=0),d,np.inf).min(1)
        d=when[prev]-category[prev]
        newer[prev,2]=np.where((d>0)&(category[prev]>=0),d,np.inf)
    return dict(viewed=shown,when=when,category=category,later=newer.min(1),offer=newer[:,0],
                own=newer[:,2],sibling=newer[:,1],earlier=older)
