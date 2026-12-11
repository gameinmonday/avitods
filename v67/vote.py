"""Swap a near-boundary candidate after agreement on both heads of independent tiny networks."""
from v61.age import experiment,write,np,against59,ROOT
from v59.rediscovery import signal
from v67.bag import OUT,SEEDS
from v10.tiny_contacts import probabilities
from v12.text_margin import predict as v12
from evaluate import blend_scores
SPEC={'primary':'majority','checks':['mean','unanimous','mean_cutoff','second_seed','third_seed'],
 'procedure':'Keep V59 higher-level residuals fixed, recompute V12 and V15 after intervention, as in V51. V15 requires at least 5 model votes, score gap <=.25, no ties and an improvement on both action and contact for a tiny-network vote. Main replaces that last vote by a 2/3 majority. Mean uses averaged class probabilities both in 1% mix and cutoff. Unanimous requires agreement of all three networks at cutoff only. Additional controls at fixed blend and single new seeds.',
 'date_splits':'D0 uses the two complementary official early folds, D1 uses D0, D2 uses D0-1, D3/4 use D0-2. Each new seed also changes the internal calibration fold. Confirm old scores bit for bit before tabulation.',
 'training_seeds':[20262,*SEEDS],'gate':'Positive early and overall, D3 >=3 folds and D4 positive, total and late shifted positive vs V59.'}
def swap(b,anchor,heads,required):
    d=b.d
    order=np.lexsort((d.item,-anchor,d.group))
    score=anchor[order];groups=d.group[order]
    tie=(groups[1:]==groups[:-1])&(score[1:]==score[:-1])
    tied=np.r_[False,tie]|np.r_[tie,False]
    best=np.full(len(b.starts),4)
    chosen=np.full(len(best),-1)
    for offset in (10,11):
        k=np.flatnonzero(b.sizes>offset)
        i=b.starts[k]+9;j=b.starts[k]+offset
        left=order[i];right=order[j]
        count=(d.raw[right]>d.raw[left]).sum(1)
        consensus=0
        for p in heads:
            consensus=consensus+((p[right,1]+p[right,2]>p[left,1]+p[left,2])&(p[right,2]>p[left,2])).astype(int)
        take=(count>best[k])&~tied[i]&~tied[j]&((score[i]-score[j])<=.25)&(consensus>=required)
        chosen[k[take]]=right[take];best[k[take]]=count[take]
    mask=chosen>=0
    i=order[b.starts[mask]+9];j=chosen[mask]
    rank=anchor.copy()
    rank[i]=anchor[j];rank[j]=anchor[i]
    return rank
def variants(b,a,base,v):
    d=b.d;part='test' if d.name=='test' else 'train'
    z=v+signal(b,a)['affordable']
    phrase=np.load(ROOT/f'results_v9/text/phrase_{part}.npy',mmap_mode='r')[d.rows]
    heads=[probabilities(d)]+[np.load(OUT/f'seed{s}/{part}.npy',mmap_mode='r')[d.rows] for s in SEEDS]
    def single(p):
        start=blend_scores(d.group,d.incumbent,p[:,1]+3*p[:,2],.01)
        return swap(b,v12(d.group,d.item,start,phrase),[p],1)
    np.testing.assert_array_equal(single(heads[0]),base)
    mean=np.mean(heads,axis=0)
    updated=dict(majority=swap(b,b.v12,heads,2),mean=single(mean),unanimous=swap(b,b.v12,heads,3),mean_cutoff=swap(b,b.v12,[mean],1),second_seed=single(heads[1]),third_seed=single(heads[2]))
    corr=[float(np.corrcoef(p[:,1]+3*p[:,2],heads[0][:,1]+3*heads[0][:,2])[0,1]) for p in heads[1:]]
    write(OUT/f'coverage_{d.name}.json',dict(queries=len(b.starts),correlations=corr,adjusted_queries={k:int(np.logical_or.reduceat(x!=base,b.starts).sum()) for k,x in updated.items()}))
    return {k:z+(x-base) for k,x in updated.items()}
if __name__=='__main__':
    experiment('v67/vote.py',SPEC,variants,OUT)
    against59(OUT,[SPEC['primary'],*SPEC['checks']])
