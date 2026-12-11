"""Estimate listing specialization from earlier query formulations, without past scores or actions."""
import argparse
import gc
import os
from pathlib import Path
import sys

for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[v]="1"
import numpy as np
import pandas as pd
from scipy import sparse

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import group_starts
from v9.history_shift import keys
from v19.bench import write
from v22.semantic import words
from v57.boundary import experiment

OUT=ROOT/"results_v60"
SPEC={"primary":"specialist","variants":["other_wording","exact_share"],
      "archive":{"0":[],"1":[0],"2":[0,1],"3":[0,1,2],"4":[0,1,2],"test":[0,1,2,3,4]},
      "data":"Earlier published impression dates and item identity only. Count each distinct item/formulation once per source date. No labels, clicks, prices, pCTR or model predictions enter the archive. D0 has no archive.",
      "exact":"Frequency of exact casefolded, whitespace-normalized query among all archived formulations of an item, counting one vote per formulation/date. Subtract smoothed reliability-weighted current-slate mean, shrink toward zero with n/(n+2).",
      "other":"Exclude the exact current formulation in numerator and denominator. Fraction of lemmatized current query terms covered on average by OTHER prior query forms for this item. Inverse document frequency from past observed wordings, clipped 1 to 5. Compare within the current slate as in exact.",
      "weights":{"other_wording":.17,"exact_share":.13,"specialist":"sum of the two independently centered adjustments"},
      "gate":"One primary recipe and two ablations specified before evaluation; positive early and >=3 winning D3 folds, positive D3,D4 and primary V11 pooled and late delta versus V45."}


def table(parts):
    vocab={}
    queries={}
    tokens=[]
    groups={}
    query_rows={}
    for part in parts:
        groups[part]=np.load(ROOT/f"cache/g_{part}.npy",mmap_mode="r")
        starts=group_starts(groups[part])
        offset=0
        local=[]
        for block in pd.read_csv(ROOT/f"data/{part}.csv.gz",usecols=["query"],dtype=str,keep_default_na=False,chunksize=100000):
            end=offset+len(block)
            lo,hi=np.searchsorted(starts,[offset,end])
            for text in block.iloc[starts[lo:hi]-offset,0]:
                key=" ".join(text.casefold().replace("ё","е").split())
                idx=queries.get(key)
                if idx is None:
                    idx=len(queries)
                    queries[key]=idx
                    terms=sorted(words(key))
                    tokens.append([vocab.setdefault(t,len(vocab)) for t in terms])
                local.append(idx)
            offset=end
        if offset!=len(groups[part]) or len(local)!=len(starts):
            raise ValueError("Inconsistent canonical raw query order")
        query_rows[part]=np.repeat(np.asarray(local,dtype=np.int32),np.diff(np.r_[starts,len(groups[part])]))
    iptr=np.r_[0,np.cumsum([len(ts) for ts in tokens])]
    cols=np.asarray([w for ts in tokens for w in ts],dtype=np.int32)
    q_terms=sparse.csr_matrix((np.ones(len(cols),np.int32),cols,iptr),shape=(len(queries),len(vocab)))
    q_terms.sort_indices()
    # Small dense table is used only to gather the current query's token counts.
    padded=np.full((len(tokens),max(map(len,tokens))),-1,dtype=np.int32)
    for k,ts in enumerate(tokens):
        padded[k,:len(ts)]=ts
    return groups,query_rows,q_terms,padded


def encode(part):
    parts=["train"] if part=="train" else ["train","test"]
    groups,query_rows,q_terms,padded=table(parts)
    compact=pd.factorize(np.concatenate([keys(s) for s in parts]),sort=False)[0].astype(np.int32)
    nitems=int(compact.max())+1
    train_items=compact[:len(groups["train"])]
    target_items=compact if part=="train" else compact[len(train_items):]
    days=np.load(ROOT/"cache/day_train.npy",mmap_mode="r")
    nqueries=q_terms.shape[0]
    dates={}
    for d in range(5):
        idx=np.flatnonzero(days==d)
        dates[d]=np.unique(train_items[idx].astype(np.int64)*nqueries+query_rows["train"][idx])
    scores=np.zeros((len(groups[part]),2),dtype=np.float32)
    coverage={}
    archive={}
    for day in ([1,2,3,4] if part=="train" else ["test"]):
        allowed=tuple(SPEC["archive"][str(day)])
        if archive.get("days")!=allowed:
            distinct,count=np.unique(np.concatenate([dates[d] for d in allowed]),return_counts=True)
            matrix=sparse.csr_matrix((count.astype(np.int32),(distinct//nqueries,distinct%nqueries)),
                                     shape=(nitems,nqueries))
            total=np.asarray(matrix.sum(axis=1)).ravel()
            used=np.unique(distinct%nqueries)
            features=matrix@q_terms
            features.sort_indices()
            df=np.asarray(q_terms[used].sum(axis=0)).ravel()
            idf=np.clip(np.log((len(used)+1)/(df+1)),1,5)
            archive["days"]=allowed
        rows=np.flatnonzero(days==day) if part=="train" else np.arange(len(target_items))
        i=target_items[rows]
        q=query_rows[part][rows]
        n=total[i]
        eq=np.asarray(matrix[i,q]).ravel()
        other=n-eq
        support=np.zeros(len(rows))
        weights=np.zeros(len(rows))
        for col in padded.T:
            term=col[q]
            ix=np.flatnonzero((term>=0)&(other>0))
            if not len(ix):
                continue
            freq=np.asarray(features[i[ix],term[ix]]).ravel()-eq[ix]
            if np.any(freq<0) or np.any(freq>other[ix]):
                raise ValueError("Excluded exact wording leaked into term counts")
            support[ix]+=idf[term[ix]]*freq
            weights[ix]+=idf[term[ix]]
        g=groups[part][rows]
        starts=group_starts(g)
        sizes=np.diff(np.r_[starts,len(g)])
        def center(value,confidence,prior):
            mean=(np.add.reduceat(value*confidence,starts)+prior)/(np.add.reduceat(confidence,starts)+1)
            return confidence*(value-np.repeat(mean,sizes))
        valid=weights>0
        prop=np.divide(support,other*weights,out=np.zeros(len(rows)),where=valid)
        conf=(other/(other+2.))*valid
        exact=np.divide(eq,n,out=np.zeros(len(n)),where=n>0)
        scores[rows,0]=.17*center(prop,conf,.35)
        # Exact match is an observed property of the earlier query/advertisement archive.
        # Empty queries cannot carry preference information.
        has_words=padded[q,0]>=0
        scores[rows,1]=.13*center(exact,(n/(n+2.))*has_words,.15)
        coverage[str(day)]={"prior":int((n>0).sum()),"exact":int((eq>0).sum()),
                            "supported_other":int(valid.sum()),"other_has_word":int((support>0).sum())}
    OUT.mkdir(exist_ok=True,parents=True)
    tmp=OUT/f"{part}.partial.npy"
    np.save(tmp,scores)
    tmp.replace(OUT/f"{part}.npy")
    write(OUT/f"coverage_{part}.json",coverage)


def variants(b,a,base,v45):
    part="test" if b.d.name=="test" else "train"
    filename=OUT/f"{part}.npy"
    if not filename.exists():
        encode(part)
    other,exact=np.load(filename,mmap_mode="r")[b.d.rows].T
    return {"specialist":v45+other+exact,"other_wording":v45+other,"exact_share":v45+exact}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["evaluate","test"])
    stage=parser.parse_args().stage
    if stage=="evaluate":
        if not (OUT/"train.npy").is_file():
            encode("train")
        gc.collect()
        experiment("v60/vocabulary.py",SPEC,variants,OUT)
    else:
        encode("test")
        old=np.load(ROOT/"results_v45/catalog/catalog/scores.npy",mmap_mode="r")
        features=np.load(OUT/"test.npy",mmap_mode="r")
        result=old+features[:,0]+features[:,1]
        if result.shape!=(len(features),) or not np.isfinite(result).all():
            raise ValueError("Invalid production score")
        np.save(OUT/"pred_test.npy",result)
