"""Isolate the V74 alternate hash's effects on votes, the 7-component mixture and hard16."""
from copy import copy
from evaluate import PreparedNDCG, standardize_by_query
from v74.hash_bag import source_values,shortlist,changed_stack,pipeline,SPARSE
from v72.category import experiment,ROOT,write,np,compare,baseline,swap
from v74.refit import OUT as ref
OUT=ROOT/'results_v77/ballot'
NAMES=['vote_only','both','mixture_only','fixed_hard','full']
SPEC={'primary':NAMES[0],'controls':NAMES[1:],
 'procedure':'Use V74 alternate hash on all 5 out-of-fold days. Main keeps original V67 scores and changes only one ballot out of eight, averaging the two raw sparse logits before deciding its sign. Both requires agreement for that ballot. Diagnostic controls change the V3 score but freeze original ballots, change only the 7 expert mixture without remapping hard16 and finally change everything as in V74.',
 'gate':'Positive early, D3 (at least 3 folds), D4 and all and late unweighted and reweighted vs V67. Other controls separate the changes and are diagnostic.'}
def variants(b,a,base,v):
    old,heads=baseline(b,a,base,v)
    d=b.d
    seed,proxy=source_values(d)
    keep=shortlist(d,proxy)
    changed,stack=changed_stack(b,seed,keep,.5)
    part='test' if d.name=='test' else 'train'
    phrase=np.load(ROOT/f'results_v9/text/phrase_{part}.npy',mmap_mode='r')[d.rows]
    prior=swap(b,b.v12,[heads.mean(axis=0)],1)
    np.testing.assert_array_equal(prior,pipeline(b,d.incumbent,heads,phrase))
    new=copy(b);new.d=copy(d);new.d.raw=d.raw.copy()
    new.d.raw[:,SPARSE]=changed.d.raw[:,SPARSE]
    vote=swap(new,b.v12,[heads.mean(axis=0)],1)
    # V67 uses 10 against ranks 11 and 12. Adjust the one binary vote
    # relative to rank 10 for both comparisons without changing their scores.
    pos=b.order[b.starts+np.minimum(b.sizes,10)-1]
    anchor=np.repeat(pos,b.sizes)
    sparse=d.raw[:,SPARSE]
    new.d.raw[:,SPARSE]=((sparse>sparse[anchor])&(seed>seed[anchor])).astype(float)
    veto=swap(new,b.v12,[heads.mean(axis=0)],1)
    fixed=copy(changed.d);fixed.z=fixed.z.copy()
    fixed.z[:,-1]=d.z[:,-1]
    _,base_stack=fixed.reconstruct()
    out=dict(vote_only=vote,both=veto,mixture_only=pipeline(b,stack,heads,phrase),
             fixed_hard=pipeline(b,base_stack,heads,phrase),full=pipeline(changed,stack,heads,phrase))
    if d.y is not None:
        m=PreparedNDCG(d.group,d.item,d.y)
        scores={k:m.mean(z) for k,z in dict(v2=d.baseline,v2_new=changed.d.reconstruct()[0],v3=d.incumbent,v3_new=stack,prior=prior,**out).items()}
        counts={k:int(np.logical_or.reduceat(z!=prior,b.starts).sum()) for k,z in out.items()}
        write(OUT/f'diagnostic_{d.name}.json',dict(scores=scores,changed=counts))
    return dict(v67=old,**{k:old+(z-prior) for k,z in out.items()})
if __name__=='__main__':
    import pandas as pd
    experiment('v77/ballot.py',SPEC,variants,OUT)
    compare(OUT,NAMES)
    a,b=[pd.read_csv(p/'per_query.csv.gz',float_precision='round_trip').set_index('query_index') for p in [OUT,ref]]
    np.testing.assert_array_equal(a.full,b.loc[a.index,'hash_ensemble_full'])
