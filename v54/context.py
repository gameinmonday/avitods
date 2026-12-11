"""Leave-one-title-out contextual modifier evidence above the text pCTR prior."""
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[name]="1"

import numpy as np
from scipy.linalg import cho_factor, cho_solve

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from v19.bench import write
from v42.returning import experiment
from v45.catalog import variants as catalog
from v46.protect import against45

OUT=ROOT/"results_v54/context"
NAMES=("modifier_lift","peer_only","corroborated")
SPEC={
    "primary":NAMES[0],"controls":list(NAMES[1:]),"anchor":"V45 catalogue",
    "evidence":"Within a search, regress pCTR log odds on combinations of title modifiers absent from its query. Residualize the local lift by the text-only pCTR teacher.",
    "balance":"Collapse exact-title repeats into one unit before building any kernel or aggregating peer responses. Response location and scale omit the entire scored title group.",
    "smoother":"Restricted terms have 2+ distinct titles but at most 65% of the slate. Unit-normalized local IDF term indicator vectors. Gram kernel cosine + 0.5 cosine squared; ridge 2.0. Exact algebraic leave-one-title-out prediction.",
    "coefficients":{"score_scale":.11,"teacher_subtraction":.75,"correction_cap_z":1.25,"seen_item_attenuation":.4},
    "controls_detail":"peer_only omits teacher subtraction. corroborated requires at least two peers with lexical cosine at least 0.30.",
    "dates":"Five evaluations; each uses only the current slate's available impression data and the existing time-split teacher predictions. No action targets for fitting the smoother.",
    "gate":"Positive pooled and early, D3 + 3/5 folds, D4 and weighted late vs V45; no post-evaluation tuning."
}


def smooth(words,pctr,teacher):
    """For each unique title use all other distinct titles as the training summaries."""
    n=len(words)
    out=np.zeros((n,3))
    if n<4: return out
    r,c=np.nonzero(words)
    if len(r)==0: return out
    _,term,counts=np.unique(words[r,c],return_inverse=True,return_counts=True)
    useful=(counts>=2)&(counts<=.65*n)
    if not useful.any(): return out
    cols=np.full(len(counts),-1,dtype=np.int32)
    cols[useful]=np.arange(useful.sum())
    member=useful[term]
    X=np.zeros((n,int(useful.sum())))
    X[r[member],cols[term[member]]]=np.sqrt(np.log((n+.5)/(counts[term[member]]+.5)))
    norm=np.linalg.norm(X,axis=1)
    X/=np.maximum(norm,1e-12)[:,None]
    cosine=X@X.T
    kernel=cosine+.5*cosine**2
    kernel.flat[::n+1]+=2.
    precision=cho_solve(cho_factor(kernel,check_finite=False),np.eye(n),check_finite=False)
    # From the leave-one-out ridge formula the coefficients on peers are
    # -precision[i,j]/precision[i,i]. Explicitly remove the own response.
    weights=-precision/np.diag(precision)[:,None]
    np.fill_diagonal(weights,0.)
    response=np.column_stack((pctr,teacher))
    peer_mean=(response.sum(axis=0)-response)/(n-1)
    peer_second=(np.square(response).sum(axis=0)-np.square(response))/(n-1)
    peer_sd=np.sqrt(np.maximum(0.,peer_second-np.square(peer_mean)))
    # Floors in raw units stabilize near-identical slates.
    z=(weights@response-weights.sum(1)[:,None]*peer_mean)/np.maximum(peer_sd,[.09,.12])
    signal=np.clip(z[:,0]-.75*z[:,1],-1.25,1.25)
    out[:,0]=signal
    out[:,1]=np.clip(z[:,0],-1.25,1.25)
    np.fill_diagonal(cosine,0.)
    out[:,2]=signal*((cosine>=.30).sum(1)>=2)
    return out


def calculate(b,a):
    part="test" if b.d.name=="test" else "train"
    words_path=ROOT/f"results_v31/intent/{part}_modifiers.npy"
    title_path=ROOT/f"nn_cache/{part}_title.npy"
    if not words_path.exists(): raise FileNotFoundError(f"Missing V31 title modifier cache: {words_path}")
    words=np.load(words_path,mmap_mode="r")[b.d.rows]
    titles=np.load(title_path,mmap_mode="r")[b.d.rows]
    p=np.clip(np.nan_to_num(a[:,0].astype(float),nan=.05),1e-4,1.-1e-4)
    logodds=np.log(p)-np.log1p(-p)
    teacher=np.asarray(b.d.raw[:,3],dtype=float)
    out=np.zeros((len(a),3),dtype=np.float32)
    for lo,n in zip(b.starts,b.sizes):
        sl=slice(lo,lo+n)
        _,first,ix,count=np.unique(titles[sl],return_index=True,return_inverse=True,return_counts=True)
        local_p=np.bincount(ix,weights=logodds[sl])/count
        local_t=np.bincount(ix,weights=teacher[sl])/count
        sig=smooth(words[lo+first],local_p,local_t)
        out[sl]=.11*sig[ix]*np.where(a[sl,8]>0,.4,1.)[:,None]
    if not np.isfinite(out).all(): raise ValueError("Invalid peer estimates")
    return out


def variants(b,a,base):
    evidence=calculate(b,a)
    incumbent=catalog(b,a,base)["catalog"].astype("float64")
    coverage={"rows":len(a),"zero_queries_in_primary":int((np.maximum.reduceat(np.abs(evidence[:,0]),b.starts)<1e-12).sum()),
              "queries":len(b.starts),"nonzero_primary":int((np.abs(evidence[:,0])>1e-12).sum()),
              "abs_quantiles":np.quantile(np.abs(evidence[:,0]),[.5,.9,.99,1]).tolist()}
    write(OUT/f"coverage_{b.d.name}.json",coverage)
    return {name:incumbent+evidence[:,j] for j,name in enumerate(NAMES)}


def self_check():
    rng=np.random.default_rng(5485)
    w=np.array([[1,2,0],[1,3,0],[2,4,0],[3,4,0],[5,0,0],[1,2,4],[2,5,0],[3,6,0]],dtype=np.int32)
    p,t=rng.normal(size=(2,len(w)))
    v=smooth(w,p,t)
    perm=rng.permutation(len(w))
    np.testing.assert_allclose(smooth(w[perm],p[perm],t[perm]),v[perm],atol=2e-14,rtol=0)
    for i in range(len(w)):
        pp=p.copy();tt=t.copy()
        pp[i]+=3.;tt[i]-=2.
        np.testing.assert_allclose(smooth(w,pp,tt)[i],v[i],rtol=0,atol=2e-14)


if __name__=="__main__":
    self_check()
    experiment("v54/context.py",SPEC,variants,OUT)
    against45(OUT,NAMES)
