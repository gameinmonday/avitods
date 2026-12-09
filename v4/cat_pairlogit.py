"""Train a CatBoost pairwise ranker on graded within-search preferences."""
import os
for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable]='1'
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
V4=Path(__file__).resolve().parent
ROOT=V4.parent
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'.catdeps'))
from catboost import CatBoostRanker,Pool
from v3.shortlist import Reader,BLOCKS

OUT=V4/'cat'
OUT.mkdir(exist_ok=True)
EXTRA={
  'base':['user_logcat_views_7d','user_item_hours_since_view','location_id_share','location_id_is_modal','location_pctr_frac','price_share','user_item_views_7d_any_fraction'],
  'text':['txt_idf_stem_query_coverage','txt_trigram_jaccard','txt_ordered_stem_coverage','txt_title_parts','txt_title_stock_delivery','txt_title_original'],
  'pretrained':['navec_unmatched_query_maxsim','navec_query_coverage','navec_title_coverage'],
  'history':['query_location_past_gain','category_location_past_gain','query_past_gain'],
  'history_context':['viewed_price_delta','viewed_recency_title_similarity','substitute_max_dominating_similarity','pctr_gap_to_more_affordable_matches','pctr_query_price_slope'],
  'offer_shape':['posting_within_hour_log_count','price_ends_ninety_nine','price_distance_to_round_mantissa'],
}
BLOCKS={block:list(dict.fromkeys(cols+EXTRA.get(block,[]))) for block,cols in BLOCKS.items()}

def arr(root,key):
    return np.load(root/'cache'/(key+'.npy'),mmap_mode='r')

def proxy(reader,rows):
    base=reader.read('base',rows,['pctr','pctr_z','pctr_pct','user_item_views_7d'])
    lex=reader.read('relative',rows,['txt_idf_prefix_query_coverage_pct','txt_trigram_jaccard_pct'])
    sem=reader.read('pretrained',rows,['navec_pool_pct','navec_query_maxsim'])
    p=np.nan_to_num(base[:,2],nan=.5)
    lexical=np.nan_to_num(lex,nan=.5)
    semantic=np.nan_to_num(sem,nan=.5)
    r=.63*p+.16*lexical[:,0]+.10*lexical[:,1]+.11*semantic[:,0]
    prior=np.column_stack([np.log(np.nan_to_num(base[:,0],nan=.05).clip(.0001,.99)),
        np.nan_to_num(base[:,1]).clip(-4,5),p,lexical[:,0],lexical[:,1],
        semantic[:,0],semantic[:,1],np.log1p(np.nan_to_num(base[:,3]).clip(0,20))])
    return r,prior.astype('float32')

def preferences(groups,gain,proxy_score):
    rng=np.random.default_rng(59137)
    starts=np.r_[0,np.flatnonzero(groups[1:]!=groups[:-1])+1,len(groups)]
    discounts=1/np.log2(2+np.arange(10))
    winner=[]; loser=[]; weights=[]
    d=np.r_[0,np.cumsum(discounts)]
    for lo,hi in zip(starts[:-1],starts[1:]):
        y=gain[lo:hi]
        if len(y)<2 or y.max()==0 or y.min()==y.max():
            continue
        order=np.argsort(-proxy_score[lo:hi],kind='stable')
        rank=np.empty(len(y),dtype='int32'); rank[order]=np.arange(len(y))
        disc=np.zeros(len(y)); disc[order[:10]]=discounts[:min(len(y),10)]
        idcg=2*d[min(np.count_nonzero(y==3),10)]+d[min(np.count_nonzero(y>0),10)]
        zeros=order[y[order]==0]
        clicks=order[y[order]==1]
        for w in np.flatnonzero(y>0):
            hard=zeros[rank[zeros]<6]
            mid=zeros[(rank[zeros]>=6)&(rank[zeros]<18)]
            tail=zeros[rank[zeros]>=18]
            # Inverse inclusion probabilities preserve the all-pairs loss when
            # emphasizing high-ranked negatives in the sampled training set.
            strata=[(hard,6),(mid,3),(tail,2)]
            if y[w]==3: strata.append((clicks,6))
            picks=[]; importance=[]
            for pool,budget in strata:
                n=len(pool)
                if n==0: continue
                size=min(budget,n)
                selected=pool if size==n else rng.choice(pool,size,replace=False)
                picks.append(selected)
                importance.append(np.full(size,n/size))
            if not picks: continue
            others=np.concatenate(picks)
            inclusion=np.concatenate(importance)
            population=sum(len(pool) for pool,_ in strata)
            weight=(y[w]-y[others])*(.10+np.abs(disc[w]-disc[others]))*inclusion/(idcg*population)
            winner.extend([lo+w]*len(others)); loser.extend((lo+others).tolist())
            weights.extend(weight)
    a=np.asarray(winner,dtype='int32'); b=np.asarray(loser,dtype='int32')
    weights=np.asarray(weights,dtype='float32')
    weights/=weights.mean()
    return a,b,weights

def fit_prior(U,a,b,w):
    D=(U[a]-U[b]).astype('float64')
    wt=w.astype('float64')/w.sum()
    def f(theta):
        s=D@theta
        loss=wt@np.logaddexp(0,-s)+.0025*(theta@theta)
        grad=-(D.T@(wt*expit(-s)))+.005*theta
        return float(loss),grad
    return minimize(f,np.zeros(U.shape[1]),method='L-BFGS-B',jac=True).x.astype('float32')

def feature_block(reader,rows,prior):
    blocks=[]; names=[]
    for block,cols in BLOCKS.items():
        blocks.append(reader.read(block,rows,cols)); names.extend(cols)
    # Differences expose semantically unusual offers even for symmetric trees.
    lex=.6*prior[:,3]+.4*prior[:,4]
    sem=prior[:,5]
    blocks.append(np.column_stack([lex-prior[:,2],sem-prior[:,2],lex-sem,
                                   .63*prior[:,2]+.26*lex+.11*sem]).astype('float32'))
    names.extend(['lex_pctr_pct_gap','semantic_pctr_pct_gap','lex_semantic_pct_gap','retrieval_proxy'])
    return np.column_stack(blocks),names

def run(stage):
    t0=time.monotonic()
    root=ROOT/'fold2' if stage=='early' else ROOT
    g,day,y=(arr(root,n) for n in ('g_train','day_train','y_train'))
    train_days=day<3 if stage=='valid' else np.ones(len(day),dtype=bool)
    # Retain just nontrivial, positive searches before constructing the explicit pairs.
    pgroup=np.unique(g[train_days & (y>0)])
    candidates=np.flatnonzero(train_days & np.isin(g,pgroup))
    reader=Reader(root,'train')
    rank,U=proxy(reader,candidates)
    grp,yy=g[candidates],y[candidates]
    a,b,w=preferences(grp,yy,rank)
    theta=fit_prior(U,a,b,w)
    used=np.unique(np.r_[a,b]); remap=np.empty(len(candidates),dtype='int32')
    remap[used]=np.arange(len(used),dtype='int32')
    pairs=np.column_stack([remap[a],remap[b]]).astype('int32')
    rows=candidates[used]
    X,names=feature_block(reader,rows,U[used])
    pool=Pool(X,label=yy[used],group_id=grp[used],pairs=pairs,pairs_weight=w,
              baseline=(U[used]@theta),feature_names=names)
    print(stage,'train rows',len(rows),'groups',np.unique(grp[used]).size,'pairs',len(w),
          'contact>click',int(np.count_nonzero((yy[a]==3)&(yy[b]==1))),
          'features',len(names),'prior',theta.tolist(),'setup_sec',round(time.monotonic()-t0,1),flush=True)
    del X
    model=CatBoostRanker(loss_function='PairLogit',iterations=180,depth=5,learning_rate=.055,
                         l2_leaf_reg=12,rsm=.8,bootstrap_type='Bernoulli',subsample=.86,sampling_unit='Group',
                         random_strength=.4,border_count=40,random_seed=145,thread_count=1,
                         allow_writing_files=False,verbose=25)
    model.fit(pool)
    del pool
    model.save_model(str(OUT/f'{stage}.cbm'))
    (OUT/f'{stage}_config.json').write_text(json.dumps({'prior':theta.tolist(),'features':names,
        'trees':180,'loss':'PairLogit','pair_count':len(w),'train_rows':len(rows),'groups':len(np.unique(grp[used]))},indent=2))
    part='valid' if stage=='valid' else 'test'
    source=Reader(root,part)
    n=int(arr(root,'valid_mask').sum()) if part=='valid' else len(arr(root,'g_test'))
    pred=np.empty(n,dtype='float32')
    for start in range(0,n,50000):
        ix=np.arange(start,min(start+50000,n))
        _,u=proxy(source,ix)
        x,_=feature_block(source,ix,u)
        pred[ix]=model.predict(x,thread_count=1)+u@theta
    if not np.isfinite(pred).all():raise ValueError('Nonfinite predictions')
    dest=OUT/f'pred_{stage}.npy'
    np.save(OUT/f'pred_{stage}.partial.npy',pred)
    (OUT/f'pred_{stage}.partial.npy').replace(dest)
    print('wrote',dest,pred.shape,'total sec',round(time.monotonic()-t0,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['valid','early','test'])
    run(p.parse_args().stage)
