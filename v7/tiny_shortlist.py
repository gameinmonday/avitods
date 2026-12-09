"""Refit the frozen V3 shortlist ranker with cross-fitted tiny-network probability features."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from boost import group_sizes, idcg_for_groups
from v3.shortlist import Reader, samples, cal_prior, rerank
from v3.common import mixture
from evaluate import PreparedNDCG

OUT = HERE/'shortlist'
NEW_FEATURES = [
    'tiny_action_log_odds', 'tiny_contact_given_action_log_odds', 'tiny_contact_log_probability',
    'tiny_log_expected_gain', 'tiny_action_percentile', 'tiny_gain_percentile',
    'tiny_contact_percentile', 'tiny_gain_z', 'tiny_gap_to_best_gain', 'tiny_shortlist_percentile',
    'tiny_gain_vs_pctr_percentile',
]

# Frozen V3 recipe. Only the eleven added columns differ between the trial and control.
TREE_PARAMS = dict(objective='lambdarank',label_gain=[0,1,2,3],lambdarank_truncation_level=11,
                   num_leaves=15,learning_rate=.055,lambda_l2=25,
                   min_data_in_leaf=285,bagging_fraction=.86,bagging_freq=1,
                   feature_fraction=.84,seed=911,num_threads=1,max_bin=95,force_col_wise=True,verbosity=-1,
                   cat_smooth=30,max_cat_threshold=24)
ROUNDS=85
CUTOFF=16


def write_array(path, values):
    temporary=path.with_suffix('.partial.npy')
    np.save(temporary,values)
    temporary.replace(path)


def validate_probabilities(values,n):
    if values.shape!=(n,3):
        raise ValueError(f'Expected {n} rows of three probabilities, got {values.shape}')
    for start in range(0,n,80000):
        a=values[start:start+80000]
        if not np.isfinite(a).all() or a.min()<0 or a.max()>1 or not np.allclose(a.sum(1),1.,atol=2e-6,rtol=0):
            raise ValueError('Expected finite typed probabilities in [0,1] summing to one')


def load_training_probabilities(stage, local_query):
    """Align the sparse OOF training window with this stage's local row indices."""
    folder=HERE/'oof'
    probs=np.load(folder/f'{stage}_probs.npy',mmap_mode='r')
    original_rows=np.load(folder/f'{stage}_rows.npy',mmap_mode='r')
    folds=np.load(folder/f'{stage}_fold.npy',mmap_mode='r')
    original_days=np.load(ROOT/'cache/day_train.npy',mmap_mode='r')
    window={'valid':3,'early':2,'test':np.inf}[stage]
    expected=np.flatnonzero(original_days<window)
    if not np.array_equal(original_rows,expected) or len(folds)!=len(expected):
        raise ValueError('OOF training predictions do not match the chronological window')
    validate_probabilities(probs,len(expected))
    if stage=='early':
        if len(local_query)!=len(expected):
            raise ValueError('Earlier fold train rows differ from OOF mapping')
        local=np.arange(len(expected))
    else:
        local=expected
    q=local_query[local]
    if len(np.unique(folds))!=3 or np.any((q[:-1]==q[1:])&(folds[:-1]!=folds[1:])):
        raise ValueError('Expected three folds containing complete queries')
    return probs,local


def percentile(values,group):
    return pd.Series(values,copy=False).groupby(group,sort=False).rank(method='average',pct=True).to_numpy(dtype='float32')


def augmented(x, names, query, selected, probabilities):
    """Probabilities come from one independently fit/checkpointed model per whole query."""
    p=probabilities.astype('float64',copy=False)
    action=np.clip(p[:,1]+p[:,2],1e-8,1-1e-8)
    conditional=np.clip(p[:,2]/action,1e-8,1-1e-8)
    gain=np.log(np.maximum(1e-8,p[:,1]+3*p[:,2]))
    sizes=group_sizes(query); starts=np.r_[0,sizes.cumsum()[:-1]]
    mean=np.add.reduceat(gain,starts)/sizes
    centered=gain-np.repeat(mean,sizes)
    std=np.sqrt(np.add.reduceat(centered*centered,starts)/sizes)
    rank=percentile(gain,query)
    add=np.column_stack([
        np.log(action[selected])-np.log1p(-action[selected]),
        np.log(conditional[selected])-np.log1p(-conditional[selected]),
        np.log(np.maximum(1e-8,p[selected,2])),gain[selected],
        percentile(action,query)[selected],rank[selected],
        percentile(p[:,2],query)[selected],(centered/np.repeat(np.maximum(std,1e-6),sizes))[selected],
        (gain-np.repeat(np.maximum.reduceat(gain,starts),sizes))[selected],
        percentile(gain[selected],query[selected]),rank[selected]-x[:,names.index('pctr_pct')],
    ]).astype('float32')
    return np.column_stack([x,add]), names+NEW_FEATURES


def make_dataset(stage,root,with_tiny):
    cache=root/'cache';read=lambda name:np.load(cache/(name+'.npy'),mmap_mode='r')
    y=read('y_train');g=read('g_train')
    rows=np.flatnonzero(read('day_train')<3) if stage=='valid' else np.arange(len(y))
    sizes=group_sizes(g[rows]); starts=np.r_[0,sizes.cumsum()[:-1]]
    active=np.maximum.reduceat(y[rows],starts)>0
    rows=rows[np.repeat(active & (sizes>1),sizes)]
    q=g[rows]
    ix,x,prior,pi,names=samples(Reader(root,'train'),rows,q,y[rows],CUTOFF,False)
    if with_tiny:
        probs,local=load_training_probabilities(stage,g)
        positions=np.searchsorted(local,rows)
        if not np.array_equal(local[positions],rows):
            raise ValueError('Missing OOF probabilities for active training rows')
        x,names=augmented(x,names,q,ix,probs[positions])
    selected=rows[ix];groups=group_sizes(g[selected]);yy=y[selected]
    gain=yy/np.repeat(idcg_for_groups(yy,groups),groups)
    coef=cal_prior(prior,gain,groups,pi)
    ds=lgb.Dataset(x,label=yy,group=groups,init_score=prior@coef,feature_name=names,
                   categorical_feature=['category','location_id'],params=TREE_PARAMS)
    ds.construct()
    return ds,coef


def score_raw(stage,root,with_tiny,model,coef):
    source='valid' if stage=='valid' else 'test'
    cache=root/'cache'
    if source=='valid':
        q=np.load(cache/'g_train.npy',mmap_mode='r')[np.load(cache/'valid_mask.npy',mmap_mode='r')]
    else:
        q=np.load(cache/'g_test.npy',mmap_mode='r')
    reader=Reader(root,source)
    if with_tiny:
        probs=np.load(ROOT/'v6/tiny'/f'probs_{stage}.npy',mmap_mode='r')
        validate_probabilities(probs,len(q))
    sizes=group_sizes(q);starts=np.r_[0,sizes.cumsum()[:-1]]
    raw=np.full(len(q),np.nan,dtype='float64')
    for lo in range(0,len(starts),3500):
        a=starts[lo];hi=lo+3500;b=starts[hi] if hi<len(starts) else len(q)
        rr=np.arange(a,b)
        ix,x,prior,_,names=samples(reader,rr,q[rr],None,CUTOFF,False)
        if with_tiny:x,_=augmented(x,names,q[rr],ix,probs[rr])
        raw[rr[ix]]=model.predict(x,num_threads=1)+prior@coef
    return q,raw


def full_recipe(anchor,query,raw,share):
    chosen=np.flatnonzero(np.isfinite(raw))
    replacement=rerank(anchor,raw[chosen],chosen,query)
    return mixture(query,anchor,replacement,share)


def run(stage,control):
    started=time.monotonic()
    root=ROOT/'fold2' if stage=='early' else ROOT
    ds,coef=make_dataset(stage,root,not control)
    model=lgb.train(dict(TREE_PARAMS),ds,num_boost_round=ROUNDS)
    del ds;gc.collect()
    q,raw=score_raw(stage,root,not control,model,coef)
    prev=ROOT/'v3'
    assessment=prev/'selection/shortlist/assessment.json'
    if not assessment.exists():
        assessment=prev/'reference/selection/shortlist/assessment.json'
    history=json.loads(assessment.read_text())
    tag='control' if control else 'pred'
    OUT.mkdir(exist_ok=True,parents=True)
    anchor=np.load(prev/f'baseline_{stage}.npy',mmap_mode='r')
    pred=full_recipe(anchor,q,raw,history['full_day3_share'])
    if pred.shape!=(len(q),) or not np.isfinite(pred).all():
        raise ValueError('Incomplete prediction')
    write_array(OUT/f'{tag}_{stage}.npy',pred)
    report=dict(stage=stage,control=control,prior_coef=coef.tolist(),count=len(q),features=NEW_FEATURES if not control else [])
    if stage=='valid':
        cache=ROOT/'cache'; days=np.load(cache/'day_train.npy',mmap_mode='r')
        vm=np.load(cache/'valid_mask.npy',mmap_mode='r');d3=days[vm]==3;d3q=q[d3]
        orig=days==3
        label=np.load(cache/'y_train.npy',mmap_mode='r')[orig];item=np.load(cache/'item_train.npy',mmap_mode='r')[orig]
        metric=PreparedNDCG(d3q,item,label)
        baseline=np.load(prev/'final_valid.npy',mmap_mode='r')
        report['day3']=metric.mean(pred[d3])
        report['frozen_day3']=metric.mean(baseline[d3])
        if control:
            report['full_control_max_abs_error']=float(np.max(np.abs(baseline-pred)))
        part=raw[d3]
        fold_errors=[]
        for info in history['folds']:
            f=info['fold']
            a=np.load(prev/f'selection/baseline_fold{f}.npy',mmap_mode='r')
            new=full_recipe(a,d3q,part,info['share'])
            write_array(OUT/f'{tag}_fold{f}.npy',new)
            if control:
                old=np.load(prev/f'selection/shortlist/inc_fold{f}.npy',mmap_mode='r')
                fold_errors.append(float(np.max(np.abs(old-new))))
        if control:
            report['fold_control_max_abs_errors']=fold_errors
    report['elapsed_seconds']=round(time.monotonic()-started,1)
    (OUT/f'{tag}_{stage}.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['valid','early','test'])
    cli.add_argument('--control',action='store_true',help='Use all published V3 shortlist features without V6 scores')
    a=cli.parse_args();run(a.stage,a.control)
