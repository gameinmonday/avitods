"""Reweight logical category groups when a single slate mixes distinct buyer histories."""
import numpy as np
from v33.exposure import ROOT,run,array
OUT=ROOT/'results_v38/groups'
SPEC={'primary':'category','idea':'A broad category can contain offers from different logical categories. Group listings by their category history signature (last recorded time, count, median viewed price); unknowns are ambiguous. Contrast each group with its competitors.',
      'support':'No information about a logged-in buyer is inferred outside that one query. Only use repeated signatures. Center within slate and shrink evidence from small subgroups. No unseen action information or labels.',
      'controls':'Recent specific history alone, and title and popularity evidence alone.',
      'gate':'Positive early and each late day, >=3/5 D3 parts, V11 late and overall positive.'}
def variants(b,a,base):
    hist=np.nan_to_num(a[:,12].astype(float),nan=-1.)
    lo=np.minimum.reduceat(hist,b.starts)
    hi=np.maximum.reduceat(hist,b.starts)
    j=np.flatnonzero(np.repeat(hi>lo,b.sizes))
    out=np.zeros((len(a),2))
    if len(j):
        q=b.d.group[j]
        _,g=np.unique(np.stack([q,hist[j],np.nan_to_num(a[j,9]),np.nan_to_num(a[j,13])],axis=1),axis=0,return_inverse=True)
        _,r=np.unique(q,return_inverse=True)
        n=np.bincount(g)[g];total=np.bincount(r)[r]
        def group_evidence(x):
            full=np.bincount(g,weights=x)[g];all_=np.bincount(r,weights=x)[r]
            return (full-x-np.divide(all_-x,total-1)*(n-1))/(n+3.)
        share=np.nan_to_num(a[j,11].astype(float))
        rec=np.exp(-np.maximum(hist[j],0.)/72.)*(hist[j]>=0)
        views=np.log1p(np.nan_to_num(a[j,9].astype(float))).clip(0,5)/5.
        activity=.45*share+.35*rec+.2*views
        residual=activity-np.bincount(r,weights=activity)[r]/total
        out[j,0]=.23*residual*np.minimum(1.,np.sqrt(n)/1.8)
        title=array(b,'text')[j]
        rel=.5*title[:,11]+.5*title[:,12]
        out[j,1]=.48*group_evidence(a[j,16].astype(float))+.19*group_evidence(np.nan_to_num(rel))
    return dict(category=out.sum(axis=1),engagement=out[:,0],coherence=out[:,1])
if __name__=='__main__':run('v38/groups.py',SPEC,variants,OUT)
