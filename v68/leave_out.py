"""Leave out each model's direct score contribution while retaining frozen upper layers and ballots."""
from v61.age import experiment,ROOT,write,np,against59
from v59.rediscovery import signal
from v8.data import COMPONENTS
from v67.vote import swap,v12,probabilities,blend_scores
OUT=ROOT/'results_v68/leave_out'
NAMES=['without_'+s for s in COMPONENTS]
SPEC={'primary':'without_pctr_teacher','components':list(COMPONENTS),
      'motivation':'V66 yielded different absolute strengths of components. Test dependence on their direct contribution in V59, especially the weak standalone teacher. Keep the originally trained 8 ballots at the V15 cutoff for comparability.',
      'rule':'For each of seven networks/tree/linear models remove its contribution then proportionally rescale the remaining six. Use original V3 late-stage share. Eighth ablation sets that share to zero. Recompute 99/1, V12 and V15 from changed mixture. Freeze V59 residual and downstream models. No refitting.',
      'gate':'Diagnostic influence and dependence only; do not promote a post hoc deletion based on one period.'}
def variants(b,a,base,v):
    d=b.d;part='test' if d.name=='test' else 'train'
    z=v+signal(b,a)['affordable']
    phrase=np.load(ROOT/f'results_v9/text/phrase_{part}.npy',mmap_mode='r')[d.rows]
    p=probabilities(d);tiny=p[:,1]+3*p[:,2]
    def layer(v3):
        start=blend_scores(d.group,v3,tiny,.01)
        return swap(b,v12(d.group,d.item,start,phrase),[p],1)
    np.testing.assert_array_equal(layer(d.incumbent),base)
    results={}
    for j,name in enumerate(NAMES):
        w=d.v2_weights.copy()
        if j<7:w[:,j]=0.;w/=w.sum(1,keepdims=True)
        _,new=d.reconstruct(weights=w,share=None if j<7 else 0.)
        results[name]=z+(layer(new)-base)
    return results
if __name__=='__main__':
    experiment('v68/leave_out.py',SPEC,variants,OUT)
    against59(OUT,NAMES)
