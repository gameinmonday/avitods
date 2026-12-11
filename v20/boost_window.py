"""Chronological conditional-softmax GBDT on overlapping V15 rank windows; rank-only pCTR."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable]="1"

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, group_starts
from v15.metric_boundary import Boundary
from v19 import bench

OUT=ROOT/"results_v20/boost"
TOP=18
WIDTH=6
STEP=3
RATE=.20
N_TREES=85
BLOCKS={
    "X": ["pctr_pct","price","item_age_days","category","user_history_present","user_views_7d","user_item_views_7d",
          "user_logcat_views_7d","user_item_hours_since_view","user_logcat_view_share_7d","user_logcat_hours_since_view",
          "price_vs_user_logcat_median_7d","query_size","price_pct","price_z","price_group_std","item_age_days_pct",
          "item_age_days_z","location_id_share","price_share","user_item_views_7d_any_fraction"],
    "text":["txt_query_words","txt_title_words","txt_idf_prefix_query_coverage","txt_ordered_stem_coverage",
            "txt_model_coverage","txt_number_coverage","txt_trigram_title_precision","txt_first_query_word_position",
            "txt_title_new","txt_title_original","txt_title_set","txt_title_parts"],
    "pretrained":["navec_pool_pct","navec_maxsim_pct","navec_worst_query_term"],
    "latent":["latent_idf_mean_cos","latent_worst_query_match"],
    "history_context":["substitute_log_price_gap","substitute_cheaper_fraction","viewed_max_title_similarity",
                       "viewed_recency_title_similarity","viewed_nearest_price_distance","user_budget_distance_percentile"],
    "offer_shape":["posting_nearest_minutes","posting_within_hour_log_count","price_round_digits","price_nearest_other_log_gap"]
}
ORIGINAL=[n for block in BLOCKS.values() for n in block]
EXTRA=["log_price_vs_semantic_peers","log_age_vs_semantic_peers","pctr_vs_semantic_percentile",
       "price_rank_vs_semantic_percentile","pctr_vs_recent_view"]
NAMES=ORIGINAL+EXTRA
PARAMS={"num_leaves":7,"learning_rate":.05,"lambda_l2":26.,"min_data_in_leaf":240,"max_bin":63,
        "bagging_fraction":1.,"feature_fraction":.90,"seed":20917,"deterministic":True,"force_col_wise":True,
        "num_threads":1,"verbosity":-1,"metric":"None","feature_pre_filter":False}


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    spec={"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"primary":"window",
          "params":PARAMS,"num_boost_round":N_TREES,"input_blocks":BLOCKS,"derived":EXTRA,
          "rank_windows":{"top":TOP,"width":WIDTH,"stride":STEP,"prior":"-0.65 log(ordinal V15 position + 0.5), 1-based position"},
          "targets":"target / full-query IDCG; divide each row weight by count of its overlapping windows",
          "query_loss":"Within-window categorical cross-entropy, weighted by the included normalized gain",
          "inference":"V15 plus 0.20 times a prediction centered on a triangular five-neighbor kernel, clipped to +/-0.6 before shrink",
          "scope":"Top 18, protect the rank-19 boundary and V15's corroborated rank-10 exchanges",
          "chronology":"d0 returns V15. Each later day fits all strictly earlier days. Test refits all days",
          "shift":"The only pCTR input is its within-query average-tie percentile. No pCTR level, z-score, spread, teacher weights, or numerical V15 margins in training",
          "acceptance":"positive pooled D1–2 and fold wins >=3 on D3, positive pooled D3–4 against both baselines and positive V11-weighted D3–4 delta vs V15"}
    path=OUT/"choice.json"
    if path.exists() and json.loads(path.read_text())!=spec:
        raise ValueError("Frozen experiment configuration already exists and differs")
    if not path.exists(): bench.write(path,spec)
    return bench.digest(path)


def read_blocks(folder,split,indices):
    x=np.empty((len(indices),len(ORIGINAL)),np.float32)
    pos=0
    for block,cols in BLOCKS.items():
        dest=folder/("v2/cache" if block in ("offer_shape","history_context") else "cache")
        names=json.loads((dest/("names.json" if block=="X" else f"{block}_names.json")).read_text())
        data=np.load(dest/f"{block}_{split}.npy",mmap_mode="r")
        c=np.array([names.index(name) for name in cols],dtype=np.int32)
        for start in range(0,len(indices),65536):
            ix=indices[start:start+65536]
            x[start:start+len(ix),pos:pos+len(c)]=data[np.ix_(ix,c)]
        pos+=len(c)
    return x


def local_features(d,idx):
    day=str(d.name)
    if day=="0":
        x=np.empty((len(idx),len(ORIGINAL)),np.float32)
        for half in (0,1):
            fold=ROOT/f"results_all_days/work/day0_fold{half}"
            local=np.load(fold/"split/test_rows.npy",mmap_mode="r")
            selected=np.flatnonzero(d.fold[idx]==half)
            source=d.rows[idx[selected]]
            pos=np.searchsorted(local,source)
            np.testing.assert_array_equal(local[pos],source)
            x[selected]=read_blocks(fold,"test",pos)
        return x
    if day=="1":
        fold=ROOT/"all_days/work/day1"
        np.testing.assert_array_equal(np.load(fold/"provenance/test_rows.npy",mmap_mode="r"),d.rows)
        return read_blocks(fold,"test",idx)
    if day=="2":
        return read_blocks(ROOT/"fold2","test",idx)
    return read_blocks(ROOT,"test" if day=="test" else "train",d.rows[idx])


def features(b,base):
    d=b.d
    order=np.lexsort((d.item,-base,d.group))
    p=np.arange(len(order))-np.repeat(b.starts,b.sizes)
    selected=order[p<TOP]
    ranks=p[p<TOP]+1
    sizes=np.minimum(b.sizes,TOP)
    starts=np.r_[0,sizes.cumsum()[:-1]]
    x=local_features(d,selected)
    col=lambda name:x[:,ORIGINAL.index(name)]
    semantic=.5*col("navec_pool_pct")+.25*col("navec_maxsim_pct")+.25*np.nan_to_num(col("txt_idf_prefix_query_coverage"))
    weights=np.exp(3*(semantic-1))
    prices=np.log1p(np.maximum(col("price"),0))
    ages=np.log1p(np.maximum(col("item_age_days"),0))
    def peer_diff(v):
        good=np.isfinite(v)
        w=weights*good
        numerator=np.nan_to_num(v)*w
        den=np.repeat(np.add.reduceat(w,starts),sizes)-w
        total=np.repeat(np.add.reduceat(numerator,starts),sizes)-numerator
        reference=np.divide(total,den,out=np.full_like(v,np.nan),where=den>1e-4)
        return v-reference
    derived=np.column_stack([peer_diff(prices),peer_diff(ages),col("pctr_pct")-semantic,
                             col("price_pct")-semantic,col("pctr_pct")-np.nan_to_num(col("viewed_recency_title_similarity"))])
    x[:,ORIGINAL.index("price")]=prices
    x[:,ORIGINAL.index("item_age_days")]=ages
    return np.column_stack([x,derived]).astype(np.float32,copy=False),selected,starts,sizes,ranks,order


def training(b,feat):
    x,rows,starts,sizes,ranks,_=feat
    metric=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    relevance=b.d.y[rows]/np.repeat(np.maximum(metric.ideal,1.),sizes)
    overlaps=np.zeros(len(rows),np.int8)
    windows=[]
    for lo in range(0,TOP-WIDTH+1,STEP):
        qs=np.flatnonzero(sizes>=lo+2)
        n=np.minimum(WIDTH,sizes[qs]-lo)
        # One rectangular chunk per query length; all included windows contain complete local candidate sets.
        for length in np.unique(n):
            share=qs[n==length]
            ix=starts[share,None]+lo+np.arange(length)
            overlaps[ix]+=1
            keep=relevance[ix].sum(axis=1)>0
            if keep.any():windows.append(ix[keep])
    ix=np.concatenate([q.ravel() for q in windows])
    group=np.concatenate([np.full(len(q),q.shape[1],dtype=np.int32) for q in windows])
    y=(relevance[ix]/overlaps[ix]).astype(np.float32)
    prior=-.65*np.log(ranks[ix]+.5)
    return x[ix],y,prior,group


def fit(history):
    x,y,prior,size=(np.concatenate(parts) for parts in zip(*history))
    starts=np.r_[0,size.cumsum()[:-1]]
    total=np.repeat(np.add.reduceat(y,starts),size)
    def objective(raw,_):
        hi=np.maximum.reduceat(raw,starts)
        exp=np.exp(raw-np.repeat(hi,size))
        prob=exp/np.repeat(np.add.reduceat(exp,starts),size)
        return total*prob-y,np.maximum(total*prob*(1-prob),1e-7)
    params=dict(PARAMS,objective=objective)
    ds=lgb.Dataset(x,label=y,init_score=prior,group=size,feature_name=NAMES,categorical_feature=["category"],params=PARAMS)
    return lgb.train(params,ds,num_boost_round=N_TREES)


def corrected(b,base,feat,model):
    if model is None:return base.copy()
    x,rows,starts,sizes,_,order=feat
    delta=model.predict(x,num_threads=1)
    # Replicating edges gives the same normalizing denominator at both ends.
    ix=np.arange(len(rows))
    lo=np.repeat(starts,sizes); hi=lo+np.repeat(sizes,sizes)-1
    neighbors=sum(w*delta[np.clip(ix+offset,lo,hi)] for offset,w in ((-2,1.),(-1,2.),(0,3.),(1,2.),(2,1.)))/9.
    move=RATE*np.clip(delta-neighbors,-.6,.6)
    protected=b.predict(.25)[1]
    move[np.repeat(protected,sizes)]=0
    long=b.sizes>TOP
    floor=np.full(len(sizes),-np.inf)
    floor[long]=np.nextafter(base[order[b.starts[long]+TOP]],np.inf)
    changed=move!=0
    out=base.copy()
    out[rows[changed]]=np.maximum(base[rows[changed]]+move[changed],np.repeat(floor,sizes)[changed])
    assert np.isfinite(out).all()
    return out


def evaluate():
    sha=freeze(); print("locked",sha,flush=True)
    ref=bench.reference()
    history=[];frames=[];support=[]
    for day in range(5):
        t=time.monotonic()
        model=fit(history) if history else None
        b=Boundary(day,labels=True)
        base=b.predict(.25)[0]
        feat=features(b,base)
        pred=corrected(b,base,feat,model)
        np.save(OUT/f"pred_day{day}.npy",pred)
        frame=bench.frame(b,{"window":pred},ref)
        frames.append(frame)
        hist=training(b,feat); history.append(hist)
        support.append({"day":day,"historical_days":list(range(day)),"training_rows_for_future":len(hist[1]),
                        "local_windows_for_future":len(hist[3]),"queries":len(b.sizes),"seconds":round(time.monotonic()-t,2)})
        print(day,round(float((frame.window-frame.v15).mean()),9),support[-1],flush=True)
        if day==2:
            bench.write(OUT/"early.json",{"frozen_sha256":sha,"results":bench.summary(pd.concat(frames,ignore_index=True).rename(columns={"window":"candidate"}))})
        del b,model,feat; gc.collect()
    table=pd.concat(frames,ignore_index=True)
    bench.report(table,["window"],OUT)
    stats=json.loads((OUT/"window.json").read_text())
    early=table[(table.day==1)|(table.day==2)]
    passed=bool((early.window-early.v15).mean()>0 and stats["fold_wins"]>=3 and
                stats["late"]["vs_v15"]["mean"]>0 and stats["late"]["vs_blend99"]["mean"]>0 and
                stats["late"]["weighted_vs_v15"]["mean"]>0)
    bench.write(OUT/"report.json",{"frozen_sha256":sha,"support":support,"passed":passed,**stats})
    if passed:
        model=fit(history)
        model.save_model(str(OUT/"model_test.txt"))
        del history
        export(model)


def export(model=None):
    if model is None:
        model=lgb.Booster(model_file=str(OUT/"model_test.txt"))
    b=Boundary("test")
    base=b.predict(.25)[0]
    pred=corrected(b,base,features(b,base),model)
    np.save(OUT/"pred_test.npy",pred)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["freeze","evaluate","test"])
    a=cli.parse_args()
    if a.stage=="evaluate": evaluate()
    elif a.stage=="freeze": print(freeze(),flush=True)
    else: export()
