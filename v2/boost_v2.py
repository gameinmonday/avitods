"""Fit a smooth conditional ranker and residual boosted trees; hold evaluation days out of fitting."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from boost import FeatureBlocks, active_indices, fit_prior, group_sizes, softmax_arrays
from evaluate import PreparedNDCG, standardize_by_query

def block(cache,src,extras):
    old = ['text','history','relative','context','latent']
    f=FeatureBlocks(cache,src,old)
    part='test' if src=='test' else 'train'
    mapping=np.flatnonzero(np.load(cache/'valid_mask.npy')) if src=='valid' else None
    for extra in extras:
        path=next((d for d in [cache,cache.parent/'v2'/'cache',ROOT/'v2'/'cache'] if (d/f'{extra}_{part}.npy').exists()),None)
        if path is None:
            raise FileNotFoundError(f'{extra}_{part}.npy')
        names=json.loads((path/f'{extra}_names.json').read_text())
        data=np.load(path/f'{extra}_{part}.npy',mmap_mode='r')
        assert len(data) == len(f.blocks[0][0]) and data.shape[1]==len(names)
        f.names.extend(names)
        f.blocks.append((data,mapping))
    return f


def prepare_data(cache,fit_rows,blocks,global_labels,group):
    y=global_labels[fit_rows]
    groups=group_sizes(group[fit_rows])
    idx,groups,idcg=active_indices(y,groups)
    rows=fit_rows[idx]
    x=blocks.gather(rows)
    y=y[idx]
    gains=y/np.repeat(idcg,groups)
    return rows,x,y,gains,groups


def run(args):
    cache = (ROOT/'fold2' if args.mode=='fold2' else ROOT)/'cache'
    out=ROOT/'v2'/'models'
    out.mkdir(exist_ok=True,parents=True)
    load=lambda n:np.load(cache/(n+'.npy'),mmap_mode='r')
    train_y=load('y_train'); group=load('g_train')
    if args.mode=='valid':
        vm=load('valid_mask'); train_rows=np.flatnonzero(~vm)
    else:
        train_rows=np.arange(len(train_y))
    blocks=block(cache,'train',args.extras)
    rows,x,y,gains,groups=prepare_data(cache,train_rows,blocks,train_y,group)
    coef=fit_prior(blocks,train_rows,train_y[train_rows],group_sizes(group[train_rows]))
    init=blocks.prior_inputs(rows) @ coef
    gam=None
    if args.gam:
        from additive_prior import AdditivePrior
        t=time.monotonic()
        gam=AdditivePrior(blocks.names)
        init=gam.fit(x,gains,groups,init)
        print(f'additive prior fit in {time.monotonic()-t:.2f}s',flush=True)
    def predict_prior(f,rows,x):
        init=f.prior_inputs(rows) @ coef
        return gam.predict(x,init) if gam else init
    lgb_params=dict(learning_rate=.055,num_leaves=args.leaves,min_data_in_leaf=400,
                    lambda_l2=args.ridge,max_bin=127,num_threads=args.threads,seed=514,
                    feature_fraction=.80,bagging_fraction=.85,bagging_freq=1,
                    force_col_wise=True,feature_pre_filter=False,verbosity=-1,
                    min_data_per_group=80,cat_smooth=30,cat_l2=12,max_cat_threshold=24,
                    metric='None')
    data=lgb.Dataset(x,label=y,group=groups,init_score=init,
                     feature_name=blocks.names,categorical_feature=blocks.cats,params=lgb_params)
    data.construct()
    del x
    gc.collect()
    gains, totals, softmax=softmax_arrays(y,groups)
    def objective(raw,_):
        p=softmax(raw)
        return totals*p-gains,np.maximum(1e-6,totals*p*(1-p))
    if args.loss=='lambda':
        lgb_params.update(objective='lambdarank',label_gain=[0,1,2,3],lambdarank_truncation_level=13)
    else:
        lgb_params['objective']=objective
    model=None
    if args.mode=='valid':
        valid=block(cache,'valid',args.extras)
        vrows=np.flatnonzero(vm)
        tune=load('day_train')[vrows]==3
        tr=np.flatnonzero(tune)
        met=PreparedNDCG(group[vrows[tr]],load('item_train')[vrows[tr]],train_y[vrows[tr]])
        tx=valid.gather(tr)
        prior=predict_prior(valid,tr,tx)
        print('prior_day3',met.mean(prior),flush=True)
        old=.4*standardize_by_query(group[vrows[tr]],load('pred_boost_valid')[tr])+.6*standardize_by_query(group[vrows[tr]],load('pred_nn_valid')[tr])
        old=standardize_by_query(group[vrows[tr]],old)
        ds=lgb.Dataset(tx,label=train_y[vrows[tr]],group=group_sizes(group[vrows[tr]]),init_score=prior,reference=data)
        def feval(pred,_):
            return 'day3_ndcg10',met.mean(pred),True
        if args.rounds:
            model=lgb.train(lgb_params,data,num_boost_round=args.rounds,valid_sets=[ds],feval=feval,
                            callbacks=[lgb.early_stopping(args.patience,first_metric_only=True),lgb.log_evaluation(25)])
        else:del ds
        pred=prior if model is None else prior+model.predict(tx,num_threads=args.threads)
        components=(old,standardize_by_query(group[vrows[tr]],pred))
        mixes={str(w):met.mean((1-w)*components[0]+w*components[1]) for w in (0,.25,.5,1)}
        report=dict(day3=met.mean(pred),incremental=mixes,rounds=(model.best_iteration if model else 0),
                    extras=args.extras,gam=args.gam,leaves=args.leaves,ridge=args.ridge,loss=args.loss)
        print(report,flush=True)
        (out/(args.tag+'.json')).write_text(json.dumps(report))
        target=valid; n=len(vrows)
    else:
        if args.rounds:
            model=lgb.train(lgb_params,data,num_boost_round=args.rounds)
        target=block(cache,'test',args.extras); n=len(load('g_test'))
    pred=np.empty(n,dtype='float32')
    for start in range(0,n,65536):
        rs=np.arange(start,min(start+65536,n))
        xx=target.gather(rs)
        score=predict_prior(target,rs,xx)
        if model is not None:score+=model.predict(xx,num_threads=args.threads)
        pred[rs]=score
    assert np.isfinite(pred).all()
    np.save(out/(args.tag+'_'+args.mode+'.npy'),pred)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['valid','test','fold2'],default='valid')
    p.add_argument('--tag',required=True)
    p.add_argument('--gam',action='store_true')
    p.add_argument('--loss',choices=['softmax','lambda'],default='softmax')
    p.add_argument('--extras',nargs='*',default=[])
    p.add_argument('--rounds',type=int,default=300)
    p.add_argument('--patience',type=int,default=45)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--leaves',type=int,default=15)
    p.add_argument('--ridge',type=float,default=25)
    run(p.parse_args())
