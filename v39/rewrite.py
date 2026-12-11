"""Distinguish repeated searches from a reformulation dropping a requested detail."""
import numpy as np
from v33.exposure import ROOT,run
from v31.intent import OUT as WORDS,encode_raw,linked_context
from v20.recent import previous,correction
from v21.fatigue import additions
OUT=ROOT/'results_v39/rewrite'
SPEC={'primary':'rewrite','controls':['retain','unchanged'],
 'development':'Days 0-2: in penalized repeats with an earlier stricter query, normalized gains on listings retaining the missing word were 28.8 vs 16.9 from softmax(0.6 V30); other listings had 26.0 vs 33.6. Unchanged queries showed less gain than forecast. V31 diagnostic weakly positive. No use of prior actions in the signal.',
 'rule':'Use V31 admissible earlier context, shared query word, missing modifier retained in one or more title(s). Give higher weight to a true broadening. Also recover partial relevance of repeated items if supported by their own matching past context. Increase V21 fatigue modestly in unchanged requests.',
 'decision':'Require pooled raw and adjusted improvements, late raw and weighted positive, both late dates positive, D3 >=3/5 positive folds.'}
def variants(b,a,base):
    part='test' if b.d.name=='test' else 'train'
    if not (WORDS/f'{part}_modifiers.npy').exists():encode_raw(part)
    queries=np.load(WORDS/f'{part}_query.npy',mmap_mode='r')
    mods=np.load(WORDS/f'{part}_modifiers.npy',mmap_mode='r')
    group=b.d.group
    src,trust=linked_context(b,a,queries)
    src=np.repeat(src,b.sizes);trust=np.repeat(trust,b.sizes)
    prev,valid,dt=previous(b,a)
    p=additions(a,prev,valid,correction(b,a,prev,valid,dt))[2]
    stable=valid&(a[:,7]>0)&(a[:,9]==a[prev,9])&(a[:,8]==a[prev,8])&(dt>=2)&(dt<=1800)
    def contrast(i,old):
        u=queries[group[i]];other=queries[old]
        c=((u[:,:,None]==other[:,None,:])&(u[:,:,None]>0)).sum(axis=(1,2))
        n=(u>0).sum(1);m=(other>0).sum(1)
        title=mods[b.d.rows[i]]
        hit=((title[:,:,None]==other[:,None,:])&(title[:,:,None]>0)).any(axis=(1,2))
        match=hit&(c>0)&(c<m)
        return (n==c)&(c>0)&(m==c),match*np.where(n==c,1.,.6)
    keep=np.zeros(len(group))
    unchanged=np.zeros_like(keep)
    i=np.flatnonzero(src>=0)
    keep[i]=.26*contrast(i,src[i])[1]*trust[i]
    j=np.flatnonzero(stable)
    same,evidence=contrast(j,group[prev[j]])
    keep[j]+=.22*(-p[j])*evidence
    unchanged[j]=.19*same*p[j]
    return dict(rewrite=keep+unchanged,retain=keep,unchanged=unchanged)
if __name__=='__main__':run('v39/rewrite.py',SPEC,variants,OUT)
