"""Ranking SVM with linear splines and explicit category and feature interactions."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key]="1"

import argparse
import ctypes as c
import json
import mmap
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, group_starts, standardize_by_query

COLUMNS = {
    "X": """pctr pctr_pct pctr_z pctr_fraction_best pctr_below_best pctr_group_median pctr_group_std
    price price_pct price_z price_group_median price_share relative_price_to_top_pctr
    item_age_days item_age_days_pct item_age_days_z item_age_days_group_median
    query_size location_id_share location_pctr_pct user_history_present
    user_item_views_7d user_item_hours_since_view user_logcat_view_share_7d user_logcat_hours_since_view
    price_vs_user_logcat_median_7d abs_price_vs_user_logcat_median seen_item_share""",
    "text": """txt_title_len txt_query_words txt_title_words txt_title_caps_frac txt_stem_title_precision
    txt_idf_prefix_query_coverage txt_ordered_stem_coverage txt_first_query_word_position txt_long_word_matches
    txt_equals_flat_query txt_trigram_query_coverage txt_trigram_title_precision txt_number_coverage
    txt_model_coverage txt_title_new txt_title_original""",
    "relative": """txt_idf_prefix_query_coverage_pct txt_idf_prefix_query_coverage_gap txt_trigram_jaccard_pct""",
    "context": """ctx_peer_extra_term_frequency ctx_top_quarter_term_lift ctx_peer_term_pctr
    ctx_best_other_title_jaccard ctx_title_duplicate_fraction ctx_peer_term_price_difference""",
    "latent": """latent_idf_mean_cos latent_idf_best_query""",
    "pretrained": """navec_pool_cosine navec_query_maxsim navec_unmatched_query_maxsim navec_pool_pct navec_maxsim_pct""",
    "history": """item_past_log_impressions item_past_gain item_past_pctr title_past_gain title_past_pctr
    query_item_past_gain query_title_past_gain query_location_past_gain category_location_past_gain""",
    "history_context": """substitute_max_title_similarity substitute_log_similar_count substitute_cheaper_fraction
    substitute_max_dominating_similarity viewed_max_title_similarity user_budget_distance_percentile
    pctr_gap_to_more_affordable_matches pctr_query_price_slope pctr_price_age_residual""",
    "offer_shape": """price_round_digits posting_within_hour_log_count price_nearest_other_log_gap price_smaller_match_fraction""",
}

INTERACTIONS = [
    ("pctr_z","pctr_group_std"), ("pctr_z","pctr_group_median"), ("pctr_z","query_size"),
    ("pctr_z","txt_idf_prefix_query_coverage"), ("pctr_z","navec_pool_pct"),
    ("pctr_z","price_pct"), ("pctr_z","item_age_days_pct"), ("pctr_z","user_item_views_7d"),
    ("pctr_z","pctr_price_age_residual"), ("price_pct","price_group_median"),
    ("price_pct","txt_idf_prefix_query_coverage"), ("price_pct","item_age_days_pct"),
    ("price_pct","user_budget_distance_percentile"), ("navec_pool_pct","txt_query_words"),
    ("txt_idf_prefix_query_coverage","txt_query_words"), ("txt_title_len","txt_query_words"),
    ("item_past_gain","item_past_log_impressions"), ("user_item_hours_since_view","user_item_views_7d"),
    ("price_vs_user_logcat_median_7d","user_logcat_view_share_7d"),
]
# Piecewise-linear basis knot locations as quantiles of fit-day feature values.
PERCENTILES=[0,.025,.10,.25,.5,.75,.9,.975,1]
LEVELS=11
COARSE=6

def library():
    src=HERE/"linear_kernel.cpp"
    out=HERE/"linear_kernel.so"
    if not out.exists() or out.stat().st_mtime<src.stat().st_mtime:
        subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC",str(src),"-o",str(out)],check=True)
    lib=c.CDLL(str(out))
    i32=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    u16=np.ctypeslib.ndpointer(np.uint16,flags="C_CONTIGUOUS")
    d64=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    base=[c.c_int]*4+[u16,i32,i32,d64,d64]
    lib.scores.argtypes=base
    lib.scores.restype=None
    lib.accumulate.argtypes=base+[c.c_bool]
    lib.accumulate.restype=None
    return lib

class Source:
    def __init__(self,parent,part):
        self.parent,self.part=parent,part
        self.cache=parent/"cache"
        self.group=self.array("g")
        self.days=self.array("day")
        self.mapping=None
        if part=="valid":
            self.mapping=np.flatnonzero(self.array("valid_mask",literal=True))
            self.group=self.group[self.mapping]
            self.days=self.days[self.mapping]
        self.features={}
        self.last_array=None
        for block,names_requested in COLUMNS.items():
            folder=self.cache if block not in ("offer_shape","history_context") else parent/"v2"/"cache"
            meta="names" if block=="X" else block+"_names"
            names=json.loads((folder/(meta+".json")).read_text())
            source=("valid" if block=="history" else "train") if part=="valid" else part
            arr=np.load(folder/f"{block}_{source}.npy",mmap_mode="r")
            mapping=self.mapping if part=="valid" and block!="history" else None
            for name in names_requested.split()+(["category"] if block=="X" else []):
                self.features[name]=(arr,names.index(name),mapping)
    def array(self,name,literal=False):
        suffix="" if literal else "_"+("train" if self.part=="valid" else self.part)
        return np.load(self.cache/(name+suffix+".npy"),mmap_mode="r")
    def column(self,name,rows):
        arr,k,mapping=self.features[name]
        if self.last_array is not arr:
            if self.last_array is not None and hasattr(self.last_array._mmap,"madvise"):
                self.last_array._mmap.madvise(mmap.MADV_DONTNEED)
            self.last_array=arr
        return arr[rows if mapping is None else mapping[rows],k]

def scale(source,fit_rows):
    rng=np.random.default_rng(5519)
    sample=np.sort(rng.choice(fit_rows,size=min(len(fit_rows),80000),replace=False))
    knots={}
    for name in source.features:
        if name=="category":continue
        vals=source.column(name,sample)
        good=vals[np.isfinite(vals)]
        if len(good):
            raw=np.quantile(good,PERCENTILES)
            points,first,counts=np.unique(raw,return_index=True,return_counts=True)
            codes=(first+(counts-1)/2.)*256
        else:points,codes=np.array([0.]),np.array([0.])
        knots[name]=points,codes
    cats=np.unique(source.column("category",fit_rows))
    return knots,cats[np.isfinite(cats)]

class Design:
    def __init__(self,src,rows,knots,cats,lib):
        self.x=np.empty((len(rows),len(knots)),np.uint16)
        for k,(name,(points,codes)) in enumerate(knots.items()):
            v=src.column(name,rows)
            encoded=np.interp(v,points,codes)
            encoded[~np.isfinite(v)]=9*256
            self.x[:,k]=np.rint(encoded).astype(np.uint16)
        category=src.column("category",rows)
        code=np.searchsorted(cats,category)
        self.cat=np.where(cats[np.minimum(code,len(cats)-1)]==category,code+1,0).astype(np.int32)
        self.ncat=len(cats)+1
        self.nc=self.ncat+1
        names=list(knots)
        self.cross=np.array([(names.index(a),names.index(b)) for a,b in INTERACTIONS],np.int32)
        self.params=(len(rows),len(knots),len(self.cross),self.ncat,self.x,self.cat,self.cross)
        self.lib=lib
        self.table=self.nc*len(knots)*LEVELS
        self.dim=self.table+len(self.cross)*COARSE**2
    def score(self,w):
        out=np.empty(len(self.x),np.float64)
        self.lib.scores(*self.params,w,out)
        return out
    def accum(self,delta,diagonal=False):
        grad=np.zeros(self.dim,np.float64)
        self.lib.accumulate(*self.params,delta,grad,diagonal)
        return grad

def comparison_pairs(source,rows):
    g=source.group[rows]
    y=source.array("y")[rows]
    starts=group_starts(g)
    proxy=(.68*source.column("pctr_pct",rows)+.18*source.column("txt_idf_prefix_query_coverage_pct",rows)
           +.14*source.column("navec_pool_pct",rows))
    disc=np.r_[0,np.cumsum(1/np.log2(2+np.arange(10)))]
    high=[];low=[];weight=[]
    for begin,end in zip(starts,np.r_[starts[1:],len(rows)]):
        yi=y[begin:end]
        ideal=disc[min(10,np.count_nonzero(yi))]+2*disc[min(10,np.sum(yi==3))]
        order=np.argsort(-proxy[begin:end],kind="stable")
        hard=np.empty(len(order))
        hard[order]=np.exp(-np.arange(len(order))/7.)
        for pos in np.flatnonzero(yi):
            other=np.flatnonzero(yi<yi[pos])
            if not len(other):continue
            mix=.5/len(other)+.5*hard[other]/hard[other].sum()
            low.append((begin+other).astype(np.int32))
            high.append(np.full(len(other),begin+pos,np.int32))
            weight.append(mix*(yi[pos]-yi[other])/ideal)
    return np.concatenate(high),np.concatenate(low),np.concatenate(weight)

def fit(design,hi,lo,pair_weight):
    n=len(design.x)
    def aggregate(byrow):
        return np.bincount(hi,weights=byrow,minlength=n)-np.bincount(lo,weights=byrow,minlength=n)
    weight_per_row=np.bincount(hi,weights=pair_weight,minlength=n)+np.bincount(lo,weights=pair_weight,minlength=n)
    curvature=design.accum(weight_per_row,True)
    base=design.x.shape[1]*LEVELS
    ridge=np.full(design.dim,68.,np.float64)
    ridge[:base]=18.
    ridge[design.table:]=42.
    scale=1/np.sqrt(ridge+curvature)
    def objective(z):
        w=z*scale
        s=design.score(w)
        h=np.maximum(0.,1.-s[hi]+s[lo])
        weighted_h=pair_weight*h
        grad=design.accum(aggregate(-weighted_h))+ridge*w
        # First differences regularize adjacent knots; missing values stay separate.
        curves=w[:design.table].reshape(-1,LEVELS)
        dif=np.diff(curves[:,:9],axis=1)
        reg=grad[:design.table].reshape(-1,LEVELS)
        reg[:,:8]-=20*dif;reg[:,1:9]+=20*dif
        loss=(np.dot(h,weighted_h)+np.dot(ridge*w,w)+20*np.sum(dif*dif))/2
        return float(loss),grad*scale
    opt=minimize(objective,np.zeros(design.dim),method="L-BFGS-B",jac=True,
                 options={"maxiter":90,"maxcor":7,"gtol":.002,"ftol":2e-8})
    print("squared-hinge",opt.nit,round(opt.fun,4),opt.message,flush=True)
    return opt.x*scale

def main(stage):
    lib=library()
    root=ROOT/"fold2" if stage=="early" else ROOT
    tr=Source(root,"train")
    cutoff={"valid":2,"early":1,"test":4}[stage]
    fit_rows=np.flatnonzero(tr.days<=cutoff)
    knots,cats=scale(tr,fit_rows)
    starts=group_starts(tr.group)
    y=tr.array('y')
    active=(tr.days[starts]<=cutoff)&(np.maximum.reduceat(y,starts)>np.minimum.reduceat(y,starts))
    rows=np.flatnonzero(np.repeat(active,np.diff(np.r_[starts,len(y)])))
    design=Design(tr,rows,knots,cats,lib)
    hi,lo,pair_weight=comparison_pairs(tr,rows)
    print("rows",len(rows),"queries",int(active.sum()),"preference pairs",len(hi),"features",design.x.shape[1],flush=True)
    del tr
    w=fit(design,hi,lo,pair_weight)
    del design,hi,lo,pair_weight
    dest=Source(root,"valid" if stage=="valid" else "test")
    out=np.empty(len(dest.days),np.float32)
    for i in range(0,len(out),120000):
        ix=np.arange(i,min(i+120000,len(out)))
        d=Design(dest,ix,knots,cats,lib)
        out[ix]=d.score(w)
    assert np.isfinite(out).all()
    np.save(HERE/f"linear_{stage}.npy",out)
    if stage=="valid":
        target=dest.array('y')[dest.mapping]
        item=dest.array('item')[dest.mapping]
        use=dest.days==3
        g=dest.group[use]
        metric=PreparedNDCG(g,item[use],target[use])
        z=standardize_by_query(g,out[use])
        b=standardize_by_query(g,np.load(ROOT/'v3/final_valid.npy',mmap_mode='r')[use])
        scores={str(w):metric.mean((1-w)*b+w*z) for w in (0.,.05,.10,.20,.35,.5,1.)}
        print('day3 frozen v3 descriptive mix',scores,flush=True)
        (HERE/"linear_day3.json").write_text(json.dumps(scores,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["valid","early","test"])
    main(p.parse_args().stage)
