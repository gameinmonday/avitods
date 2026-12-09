"""Estimate an additive lexical-intent correction to the frozen v4 ranking."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import gc
import json
from pathlib import Path
import sys
import time
import numpy as np
import lightgbm as lgb

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import standardize_by_query
from v3.shortlist import Reader

BROAD={
 'base':'pctr pctr_pct pctr_z pctr_fraction_best pctr_group_median pctr_group_std price_pct price_z item_age_days item_age_days_pct category location_id_share user_known user_views_7d user_item_views_7d user_item_hours_since_view user_logcat_view_share_7d abs_price_vs_user_logcat_median price_vs_user_logcat_median_7d query_size',
 'text':'txt_title_words txt_query_words txt_idf_prefix_query_coverage txt_trigram_title_precision txt_number_coverage txt_model_coverage txt_ordered_stem_coverage txt_stem_title_precision txt_caps',
 'relative':'txt_idf_prefix_query_coverage_pct txt_trigram_jaccard_pct txt_trigram_title_precision_pct',
 'pretrained':'navec_query_maxsim navec_title_maxsim navec_pool_pct',
 'latent':'latent_idf_mean_cos latent_worst_query_match',
 'context':'ctx_peer_term_pctr ctx_best_other_title_jaccard ctx_title_duplicate_fraction ctx_peer_term_price_difference',
 'history':'item_past_log_impressions item_past_gain title_past_gain query_title_past_gain',
 'history_context':'substitute_pctr_gap substitute_log_price_gap viewed_max_title_similarity pctr_price_age_residual user_budget_distance_percentile',
 'offer_shape':'price_round_digits posting_nearest_minutes'
}
BROAD['text']=BROAD['text'].replace('txt_caps','txt_title_caps_frac')
CONTROLS={'base':'category pctr_pct price_pct user_history_present',
          'text':'txt_query_words txt_title_words',
          'relative':'txt_idf_prefix_query_coverage_pct',
          'pretrained':'navec_pool_pct'}

def arr(root,name):return np.load(root/'cache'/(name+'.npy'),mmap_mode='r')
def grid(reader,rows,blocks):
    return np.column_stack([reader.read(k,rows,v.split()) for k,v in blocks.items()])

def groups(g):
    starts=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
    return starts,np.diff(np.r_[starts,len(g)])
def weights(y,starts,sizes):
    d=np.r_[0,np.cumsum(1/np.log2(2+np.arange(10)))]
    n3=np.add.reduceat((y==3).astype(np.int32),starts)
    n1=np.add.reduceat((y==1).astype(np.int32),starts)
    return np.repeat(1/np.maximum(d[(n3+n1).clip(max=10)]+2*d[n3.clip(max=10)],1),sizes).astype('float32')

def nuisance(X,y,wt,g):
    fold=((g.astype('int64')*2654435761+12345)%2147483647)%3
    out=np.empty(len(y),dtype='float32')
    for k in range(3):
        fit=fold!=k
        tr=lgb.Dataset(X[fit],label=y[fit]/3,weight=wt[fit],free_raw_data=True)
        par=dict(objective='cross_entropy',learning_rate=.075,num_leaves=15,min_data_in_leaf=300,
                 lambda_l2=8,max_bin=63,verbosity=-1,num_threads=1,force_col_wise=True,seed=610+k)
        model=lgb.train(par,tr,num_boost_round=80)
        out[~fit]=model.predict(X[~fit],raw_score=True,num_threads=1)
    return out

def intent_matrix(reader,rows,source_rows,physical_part):
    vals=np.load(HERE/f'features_{physical_part}.npy',mmap_mode='r')[source_rows]
    return np.column_stack([vals,grid(reader,rows,CONTROLS)])

def run(stage):
    t0=time.monotonic()
    root=ROOT/'fold2' if stage=='early' else ROOT
    d=arr(root,'day_train'); g=arr(root,'g_train'); y=arr(root,'y_train')
    past=(d<3) if stage=='valid' else np.ones(len(d),dtype=bool)
    active=np.unique(g[past & (y>0)])
    rows=np.flatnonzero(past & np.isin(g,active))
    origday=arr(ROOT,'day_train')
    original_train=np.flatnonzero(origday<2)[rows] if stage=='early' else rows
    grp=g[rows]; labels=y[rows].astype('float32')
    starts,sizes=groups(grp); wt=weights(labels,starts,sizes)
    reader=Reader(root,'train')
    X=grid(reader,rows,BROAD)
    offset=nuisance(X,labels,wt,grp)
    del X;gc.collect()
    print('out-of-group nuisance fit',stage,len(rows),'rows',len(sizes),'positive queries',round(time.monotonic()-t0,1),'sec',flush=True)
    U=intent_matrix(reader,rows,original_train,'train')
    targets=labels*wt
    mass=np.add.reduceat(targets,starts)
    response=np.repeat(mass,sizes)
    def softmax(raw,train):
        raw=raw+offset
        p=np.exp(raw-np.repeat(np.maximum.reduceat(raw,starts),sizes))
        p/=np.repeat(np.add.reduceat(p,starts),sizes)
        return p*response-targets,np.maximum(p*(1-p)*response,1e-5)
    ds=lgb.Dataset(U,label=labels,group=sizes,free_raw_data=True)
    params=dict(objective=softmax,learning_rate=.045,num_leaves=9,max_depth=5,min_data_in_leaf=350,
                lambda_l2=12,feature_fraction=.95,num_threads=1,max_bin=63,verbosity=-1,seed=917,force_col_wise=True)
    model=lgb.train(params,ds,num_boost_round=95)
    model.save_model(str(HERE/f'model_{stage}.txt'))
    names=json.loads((HERE/'names.json').read_text())+[s for col in CONTROLS.values() for s in col.split()]
    imp=model.feature_importance(importance_type='gain')
    print(stage,'top residual features',sorted(zip(names,imp),key=lambda t:-t[1])[:15],flush=True)
    del U,ds;gc.collect()
    rawpart='valid' if stage=='valid' else 'test'
    source=Reader(root,rawpart)
    if stage=='valid':
        vm=arr(root,'valid_mask'); physical=np.flatnonzero(vm); group=g[vm]; rawpart='train'
    elif stage=='early':
        physical=np.flatnonzero(origday==2); group=arr(root,'g_test');rawpart='train'
    else:
        group=arr(root,'g_test');physical=np.arange(len(group))
    R=np.empty(len(group),dtype='float32')
    for start in range(0,len(group),65000):
        ix=np.arange(start,min(start+65000,len(group)))
        U=intent_matrix(source,ix,physical[ix],rawpart)
        R[ix]=model.predict(U,raw_score=True,num_threads=1)
    ss,sz=groups(group)
    R-=np.repeat(np.add.reduceat(R,ss)/sz,sz)
    # The correction preserves its own calibrated confidence in each query.
    # A query with similar attribute evidence for all rows receives a small update.
    adj=1.5*np.clip(R,-1.25,1.25)
    anchor=np.load(ROOT/'v3'/f'final_{stage}.npy',mmap_mode='r')
    pred=standardize_by_query(group,anchor)+adj
    assert np.isfinite(pred).all()
    np.save(HERE/f'pred_{stage}.partial.npy',pred)
    (HERE/f'pred_{stage}.partial.npy').replace(HERE/f'pred_{stage}.npy')
    if stage=='valid':
        only3=d[vm]==3; g3=group[only3]
        for j in range(5):
            ref=np.load(ROOT/'v3/selection/shortlist'/f'inc_fold{j}.npy',mmap_mode='r')
            np.save(HERE/f'pred_fold{j}.npy',standardize_by_query(g3,ref)+adj[only3])
    print(stage,len(pred),'rows | correction sd',float(adj.std()),'| seconds',round(time.monotonic()-t0,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['valid','early','test'])
    run(p.parse_args().stage)
