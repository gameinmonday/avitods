"""Reproducible CPU XGBoost rankers for relevance-weighted top-10 search."""
import argparse
import gc
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import xgboost as xgb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from boost import group_sizes, idcg_for_groups
from evaluate import PreparedNDCG, standardize_by_query
from v3.shortlist import Reader, BLOCKS, cal_prior, competitive

OUT = HERE / 'xgb'
SETTINGS = {
    'ndcg': dict(objective='rank:ndcg', lambdarank_pair_method='topk',
                 lambdarank_num_pair_per_sample=10, max_depth=4, min_child_weight=32,
                 reg_lambda=12., rounds=140),
    'pairwise': dict(objective='rank:pairwise', lambdarank_pair_method='mean',
                     lambdarank_num_pair_per_sample=5, max_depth=3, min_child_weight=40,
                     reg_lambda=20., rounds=180)
}
PEER_NAMES = ['eligible_quality_dominance','eligible_price_dominance','eligible_offer_advantage',
              'eligible_alternative_price','eligible_alternative_pctr','eligible_near_share',
              'eligible_more_relevant_cheaper_share']

def features(reader, rows, group):
    names = [name for cols in BLOCKS.values() for name in cols] + PEER_NAMES
    x = np.empty((len(rows), len(names)), dtype=np.float32)
    pos = 0
    for block,cols in BLOCKS.items():
        x[:,pos:pos+len(cols)] = reader.read(block, rows, cols)
        pos += len(cols)
    def col(name):
        return x[:,names.index(name)]
    pct = np.nan_to_num(col('pctr_pct'), nan=.5)
    lex = np.nan_to_num(.46*col('txt_idf_prefix_query_coverage_pct')
                        + .34*col('txt_trigram_jaccard_pct') + .20*col('navec_maxsim_pct'), nan=.5)
    proxy = .68*pct + .32*lex
    sizes = group_sizes(group)
    starts = np.r_[0,sizes.cumsum()[:-1]]
    rank = np.empty(len(rows), dtype=np.int32)
    rank[np.lexsort((-proxy, group))] = 1+np.arange(len(rows))-np.repeat(starts,sizes)
    log_price = np.log1p(np.nan_to_num(col('price'),nan=0).clip(0,1e12))
    x[:,pos:] = competitive(group,rank,log_price,pct,lex,20)
    prior = np.column_stack([np.log(np.nan_to_num(col('pctr')).clip(.0005,.99)),
                             pct,np.nan_to_num(col('pctr_z')).clip(-4,5),lex]).astype(np.float64)
    x[~np.isfinite(x)]=np.nan
    return x,names,prior


def encode_categories(x,names,codes=None):
    if codes is None:
        codes = {}
        for name in ('location_id','category'):
            values=x[:,names.index(name)]
            codes[name]=np.unique(values[np.isfinite(values)])
    for name,vocab in codes.items():
        col=x[:,names.index(name)]
        category=np.searchsorted(vocab,col)
        known=(category<len(vocab)) & np.isfinite(col)
        known &= vocab[np.minimum(category,len(vocab)-1)]==col
        x[:,names.index(name)]=np.where(known,category,np.nan)
    return codes


def fit_predict(args):
    OUT.mkdir(exist_ok=True,parents=True)
    root = ROOT/'fold2' if args.mode=='early' else ROOT
    cache = root/'cache'
    load = lambda n: np.load(cache/(n+'.npy'),mmap_mode='r')
    y = load('y_train'); group = load('g_train')
    rows = np.flatnonzero(load('day_train')<3) if args.mode=='valid' else np.arange(len(y))
    groups = group_sizes(group[rows])
    starts = np.r_[0,groups.cumsum()[:-1]]
    useful = (np.maximum.reduceat(y[rows],starts)>0)&(groups>1)
    rows = rows[np.repeat(useful,groups)]
    groups = groups[useful]
    x,names,prior = features(Reader(root,'train'),rows,group[rows])
    codes = encode_categories(x,names)
    if args.variant=='ndcg':
        prior=prior[:,:3]
    target = y[rows]
    gains = target / np.repeat(idcg_for_groups(target,groups),groups)
    coef = cal_prior(prior,gains,groups,np.ones(len(target),dtype=np.float32))
    types = ['c' if name in codes else 'q' for name in names]
    matrix = xgb.QuantileDMatrix(x,label=target,group=groups,base_margin=prior@coef,
                                 max_bin=96,feature_names=names,feature_types=types,
                                 enable_categorical=True,nthread=args.threads)
    del x,prior
    gc.collect()
    params = dict(SETTINGS[args.variant])
    rounds = params.pop('rounds')
    params.update(tree_method='hist',device='cpu',max_bin=96,nthread=args.threads,
                  seed=1741,learning_rate=.055,subsample=.85,colsample_bytree=.86,
                  max_cat_to_onehot=8,max_cat_threshold=32,ndcg_exp_gain=False,
                  disable_default_eval_metric=True,verbosity=1)
    print('training',len(rows),'groups',len(groups),'coef',coef,flush=True)
    model = xgb.train(params,matrix,num_boost_round=rounds)
    del matrix
    gc.collect()
    source = 'valid' if args.mode=='valid' else 'test'
    g = group[load('valid_mask')] if source=='valid' else load('g_test')
    reader = Reader(root,source)
    test_groups = group_sizes(g)
    starts = np.r_[0,test_groups.cumsum()[:-1]]
    pred = np.empty(len(g),dtype=np.float32)
    for lo in range(0,len(starts),2300):
        hi=min(lo+2300,len(starts))
        begin=starts[lo];end=starts[hi] if hi<len(starts) else len(g)
        r=np.arange(begin,end)
        x,names,prior=features(reader,r,g[r])
        encode_categories(x,names,codes)
        if args.variant=='ndcg':
            prior=prior[:,:3]
        inp=xgb.DMatrix(x,base_margin=prior@coef,feature_names=names,feature_types=types,
                        enable_categorical=True,nthread=args.threads)
        pred[r]=model.predict(inp)
    if not np.isfinite(pred).all():
        raise ValueError('Non-finite XGBoost prediction.')
    np.save(OUT/f'{args.variant}_{args.mode}.npy',pred)
    if args.mode=='valid':
        vm=load('valid_mask');days=load('day_train');v=days[vm]==3;real=np.flatnonzero(days==3)
        m=PreparedNDCG(group[real],load('item_train')[real],y[real])
        v3=np.load(ROOT/'v3/final_valid.npy',mmap_mode='r')[v]
        b=standardize_by_query(g[v],v3);cand=standardize_by_query(g[v],pred[v])
        scores={w:m.mean((1-w)*b+w*cand) for w in (0.,.10,.25,.5,1.)}
        print('day3',scores,flush=True)
        (OUT/f'{args.variant}_pilot.json').write_text(json.dumps(dict(scores=scores,
            prior=coef.tolist(),settings=SETTINGS[args.variant],max_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
    print('peak RSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['valid','early','test'],default='valid')
    p.add_argument('--variant',choices=list(SETTINGS),required=True)
    p.add_argument('--threads',type=int,default=1)
    t=time.monotonic()
    fit_predict(p.parse_args())
    print('elapsed_seconds',round(time.monotonic()-t,1),flush=True)
