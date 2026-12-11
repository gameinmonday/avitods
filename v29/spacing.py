"""Look for unusually clustered publication times conditional on the list's age profile."""
from v28.common import ROOT,array,restore,reference,frame,digest,compare28,write,Boundary
import numpy as np
import pandas as pd
from scipy.special import ndtr
OUT=ROOT/'results_v29/spacing'
SPEC={'primary':'surprise','control':'catalog',
      'hypothesis':'A two minute gap between older listings is substantially rarer than the same gap between new items. A batch may have high lexical precision but poor click utility.',
      'model':'Normal reference in log(1+age) space. Each item gets a two-sided nearest-neighbor probability adjusted by query size. Smooth penalty below 1% probability, maximum -0.14, softened for prior views. Bound at 3h, ignore tiny lists. Catalog multiplies the penalty by proximity of prices and similarity of titles.',
      'scope':'One fixed physical spacing model, compare against V27 on all days and V11 weights. Require both late days positive, >=3 positive folds on D3, positive late reweighting.'}
def penalty(b):
    a=array(b)
    u=np.log1p(a[:,2].astype(float))
    sizes=b.sizes
    def rp(vals):return np.repeat(vals,sizes)
    mu=rp(np.add.reduceat(u,b.starts)/sizes)
    sigma=rp(np.sqrt(np.add.reduceat((u-mu)**2,b.starts)/sizes)).clip(.25,4)
    order=np.lexsort((u,b.d.group))
    gap=np.diff(u[order])
    gap[b.d.group[order[1:]]!=b.d.group[order[:-1]]]=np.inf
    around=np.minimum(np.r_[np.inf,gap],np.r_[gap,np.inf])
    k=np.where(np.r_[np.inf,gap]<np.r_[gap,np.inf],np.arange(len(u))-1,np.arange(len(u))+1).clip(0,len(u)-1)
    near=np.empty_like(order)
    near[order]=order[k]
    dist=np.abs(u-u[near])
    freq=ndtr((u+dist-mu)/sigma)-ndtr((u-dist-mu)/sigma)
    p=1-np.maximum(0,1-freq)**(rp(sizes)-1)
    evidence=np.clip(np.log10(.01/np.maximum(p,1e-6))/2.5,0,1)
    recent=np.exp(-np.abs(a[:,2].astype(float)-a[near,2])*24/3)
    bad=(rp(sizes)<8)|(a[:,8]>0)
    strength=np.where(bad,0.,-.14*recent*evidence)
    peer=np.exp(-np.abs(np.log1p(a[:,1])-np.log1p(a[near,1]))/.3)
    sim=array(b,'context')[:,7].astype(float)
    return strength,strength*(.5+.55*peer+.45*np.nan_to_num(sim))
def main():
    write(OUT/'choice.json',{**SPEC,'sha256':digest(ROOT/'v29/spacing.py')})
    ref=reference()
    frames=[]
    for day in range(5):
        b=Boundary(day,labels=True)
        v=restore(b)[0]
        base,cat=penalty(b)
        frames.append(frame(b,dict(v27=v,surprise=v+base,catalog=v+cat),ref))
        del b
    compare28(pd.concat(frames,ignore_index=True),['surprise','catalog'],OUT)
if __name__=='__main__':main()
