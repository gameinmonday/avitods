"""Probe three fixed signals in the contrastive representation. First day unchanged."""
from v190.diagnose import get,HEAD
from v186.context import current,against,trial,ROOT,np,pd,write,digest
OUT=ROOT/'results_v190/tilt'
NAMES=['conditional','favorite','teacher']
SPEC=dict(primary='conditional',anchor='V183 expensive',
    source={name:digest(ROOT/name) for name in ['v190/tokens.py','v190/retrieval.py','v190/diagnose.py','v186/context.py']},
    fit='Without target. For every sampled group predict its query in a categorical minibatch from a set of up to eight sampled titles and from one title. Predict its other titles from the first title. Auxiliary task predicting centered within-query pCTR from query and title representations.',
    plan='Fit days D0→1, D0–1→2, D0–2→3,4, D0→4 independently. D0 unchanged. For D1–2 normalized action residuals among unseen rows positive on both days for conditional relevance (z=4.78), excess similarity to high-pCTR peers (z=4.86) and predicted relative pCTR (z=4.78). Slopes .618, 2.93, .264. Use approx. 1/5 of each fitted slope for fixed perturbations.',
    rules='Center per slate, apply to unseen rows only. Clip to ±0.10. Conditional uses title-query cosine after projection onto the average of all other titles. Favorite compares other titles weighted by pCTR with all other titles. Teacher uses the predicted relative pCTR head.',
    gate='Positive D1–2, D3 (3/5 groups), D4, late, all, weighted late/all vs V183. Check actions and full gap. D0–4 are reused.')
def shifts(b,a,f):
    effects={}
    for k,index,scale in zip(NAMES,[4,5,2],[.12,.60,.05]):
        v=f[:,index].astype(float)
        within=v-np.repeat(np.add.reduceat(v,b.starts)/b.sizes,b.sizes)
        effects[k]=np.clip(within*scale,-.10,.10)*(a[:,8]==0)
    return effects
def score(b,a,z):
    day=int(b.d.name)
    base=current(b,a,z)[0]
    if day==0:return {k:base.copy() for k in NAMES}
    return {k:base+d for k,d in shifts(b,a,get(day)).items()}
if __name__=='__main__':
    trial('v190/tilt.py',SPEC,OUT,score,NAMES)
    against(OUT,NAMES)
    from v200.evaluate import full
    full(OUT,lambda b,a,base:{k:base+d for k,d in shifts(b,a,get(4,1)).items()})
