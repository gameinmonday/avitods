"""Integrate an independent signed-hash sparse expert through V3, V12, and V67."""
import argparse
from copy import copy
import json
import os
from pathlib import Path
import sys

for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import blend_scores, group_starts, PreparedNDCG, standardize_by_query
from v8.data import COMPONENTS
from v12.text_margin import predict as text_margin
from v67.vote import swap
from v70.consensus import compare,experiment,write
from v72.category import baseline
from v74.refit import OUT,SALT,sha

NAMES=["hash_ensemble","hash_only","hash_ensemble_full"]
SPARSE=COMPONENTS.index("sparse")
SPEC={"primary":NAMES[0],"methods":NAMES,"hash":"XOR the unfinalized hash with 0xA724BA91 before the original avalanche. Both signed sparse spaces (2^14 tabular and 2^19 lexical) keep original width.",
      "seed":SALT,"schedule":{"0":"Keep V67 except full-history diagnostic fitted on the complementary half of whole day-0 queries.",
        "1":"Keep V67 except full-history diagnostic fitted on day 0.","2":[0,1],"3":[0,1,2],"4":[0,1,2],"test":[0,1,2,3,4]},
      "fit":"Active complete historical slates, IDCG-normalized conditional softmax, original ridge 3/12, 45 L-BFGS iterations. Held dates excluded before selecting labels or positive searches.",
      "mix":"Two raw logits averaged 50/50 within the single sparse expert, then within-query standardization and original fold-specific V2 weights. hash_only entirely replaces the original sparse logit.",
      "upstream":"Keep frozen hard16 model and proxy-selected top16, remap raw within-shortlist scores to the NEW V2 anchor mean and scale. Recompute V3, original 1% tiny mixture, fixed V12 text, and V67 boundary swap. The sparse expert gets one updated ballot and the hard16 ballot is likewise refreshed. V59 contextual residuals stay fixed.",
      "stability":"Require positive D2,D3,D4, 3/5 D3 folds, raw and V11-reweighted all and late positive vs V67. Single predeclared seed and blend share.",
      "refit_sha256":sha(ROOT/"v74/refit.py"),"reference_cpp_sha256":sha(ROOT/"v2/sparse_features.cpp")}


def proxy_source(folder,part,rows):
    cache=folder/"cache"
    def cols(block,fields):
        inf="names.json" if block=="X" else f"{block}_names.json"
        names=json.loads((cache/inf).read_text())
        a=np.load(cache/f"{block}_{part}.npy",mmap_mode="r")
        return [a[rows,names.index(k)] for k in fields]
    pct,=cols("X",["pctr_pct"])
    x,y=cols("relative",["txt_idf_prefix_query_coverage_pct","txt_trigram_jaccard_pct"])
    semantic,=cols("pretrained",["navec_maxsim_pct"])
    return .68*np.nan_to_num(pct,nan=.5)+.32*np.nan_to_num(.46*x+.34*y+.20*semantic,nan=.5)


def source_values(d):
    day=d.name
    if day=="0":
        p=np.empty(len(d.rows),np.float32);s=np.empty(len(p),np.float32)
        for half,stage in ((0,"0a"),(1,"0b")):
            local=ROOT/f"results_all_days/work/day0_fold{half}"
            idx=np.flatnonzero(d.fold==half)
            np.testing.assert_array_equal(d.rows[idx],np.load(local/"split/test_rows.npy"))
            p[idx]=proxy_source(local,"test",np.arange(len(idx)))
            s[idx]=np.load(OUT/f"pred_{stage}.npy")
    else:
        local=ROOT/"all_days/work/day1" if day=="1" else ROOT/"fold2" if day=="2" else ROOT
        rows=np.arange(len(d.rows)) if day in ("1","2") else d.rows
        part="train" if day in ("3","4") else "test"
        p=proxy_source(local,part,rows)
        s=np.load(OUT/f"pred_{day}.npy",mmap_mode="r")
    if s.shape!=d.rows.shape or not np.isfinite(s).all():raise ValueError("Sparse coverage mismatch")
    return s,p


def shortlist(d,p):
    starts=group_starts(d.group); sizes=np.diff(np.r_[starts,len(p)])
    order=np.lexsort((-p,d.group))
    inside=np.arange(len(p))-np.repeat(starts,sizes)<16
    keep=np.sort(order[inside])
    outside=order[~inside]
    np.testing.assert_array_equal(d.raw[outside,-1],d.baseline[outside])
    return keep


def update_shortlist(d,new_base,keep):
    old_base=d.baseline[keep];new=new_base[keep]
    starts=group_starts(d.group[keep]);sizes=np.diff(np.r_[starts,len(keep)])
    old_mean=np.repeat(np.add.reduceat(old_base,starts)/sizes,sizes)
    new_mean=np.repeat(np.add.reduceat(new,starts)/sizes,sizes)
    ss_old=np.add.reduceat((old_base-old_mean)**2,starts)
    ss_new=np.add.reduceat((new-new_mean)**2,starts)
    # A constant old anchor hides the model's within-shortlist signal. Singletons
    # have no such ambiguity. Fail explicitly on a genuinely newly split tie.
    if np.any((ss_old==0)&(ss_new>0)&(sizes>1)):
        raise ValueError("Unrecoverable tied old hard16 slate")
    ratio=np.sqrt(np.divide(ss_new,ss_old,out=np.ones_like(ss_new),where=ss_old>0))
    old=d.raw[keep,-1]
    hard=new_base.copy()
    hard[keep]=old+(new_mean-old_mean)+(old-old_mean)*(np.repeat(ratio,sizes)-1.)
    return hard


def changed_stack(b,seed,keep,weight):
    d=b.d; newd=copy(d)
    original=d.raw[:,SPARSE]
    sparse=original+weight*(seed.astype(float)-original)
    newd.raw=d.raw.copy();newd.z=d.z.copy()
    newd.raw[:,SPARSE]=sparse
    newd.z[:,SPARSE]=standardize_by_query(d.group,sparse)
    anchor,_=newd.reconstruct()
    hard=update_shortlist(d,anchor,keep)
    newd.raw[:,-1]=hard
    newd.z[:,-1]=standardize_by_query(d.group,hard)
    _,v3=newd.reconstruct()
    changed=copy(b);changed.d=newd
    return changed,v3


def pipeline(b,v3,heads,phrase):
    d=b.d
    tiny=heads[0,:,1]+3*heads[0,:,2]
    base=blend_scores(d.group,v3,tiny,.01)
    v12=text_margin(d.group,d.item,base,phrase)
    return swap(b,v12,[heads.mean(axis=0)],1)


def variants(b,a,base,v):
    d=b.d
    v67,heads=baseline(b,a,base,v)
    part="test" if d.name=="test" else "train"
    phrase=np.load(ROOT/f"results_v9/text/phrase_{part}.npy",mmap_mode="r")[d.rows]
    old=pipeline(b,d.incumbent,heads,phrase)
    seed,proxy=source_values(d)
    keep=shortlist(d,proxy)
    recomputed,v3=changed_stack(b,seed,keep,0.)
    np.testing.assert_array_equal(v3,d.incumbent)
    np.testing.assert_array_equal(old,pipeline(recomputed,v3,heads,phrase))
    result=dict(v67=v67)
    for name,weight in (("hash_ensemble",.5),("hash_only",1.)):
        changed,new_v3=changed_stack(b,seed,keep,weight)
        actual=v67+(pipeline(changed,new_v3,heads,phrase)-old)
        if name=="hash_ensemble":result["hash_ensemble_full"]=actual
        result[name]=v67 if d.name in ("0","1") else actual
    if d.y is not None:
        m=PreparedNDCG(d.group,d.item,d.y)
        original=d.raw[:,SPARSE]
        zz=standardize_by_query(d.group,seed)
        nonconstant=d.z[:,SPARSE]!=0
        write(OUT/f"diagnostic_{d.name}.json",dict(day=d.name,rows=len(seed),
              original=m.mean(original),new=m.mean(seed),ensemble=m.mean((seed+original)/2),
              sparse_within_query_pearson=float(np.corrcoef(zz[nonconstant],d.z[nonconstant,SPARSE])[0,1])))
    return result


def export():
    from v47.posterior import frozen,Boundary
    b=Boundary("test",labels=False)
    a,base,_,v=frozen(b)
    pred=variants(b,a,base,v)
    ref=ROOT/"results_v67/vote/mean_cutoff/scores.npy"
    if ref.is_file():
        np.testing.assert_array_equal(pred["v67"],np.load(ref,mmap_mode="r"))
    for name in ["hash_ensemble","hash_only"]:
        np.save(OUT/f"test_{name}.npy",pred[name])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("stage",choices=["evaluate","test"])
    stage=parser.parse_args().stage
    if stage=="test":export()
    else:
        experiment("v74/hash_bag.py",SPEC,variants,OUT)
        compare(OUT,NAMES)
