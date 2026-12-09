"""Propose one pair exchange from beyond the first-stage shortlist."""
import argparse
import os
import sys
from pathlib import Path

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import lightgbm as lgb
import numpy as np
from scipy.special import expit, logit

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import group_starts, standardize_by_query
from v3.shortlist import Reader
from v3.common import Rows
from boost import idcg_for_groups

OUT=ROOT/'v5/tail'
BLOCKS={
    'base': ['pctr_pct','pctr_z','price_pct','item_age_days_pct','price_vs_user_logcat_median_7d','user_item_views_7d','user_item_hours_since_view','user_logcat_view_share_7d','category','query_size'],
    'relative':['txt_idf_prefix_query_coverage_pct','txt_trigram_jaccard_pct'],
    'pretrained':['navec_maxsim_pct','navec_worst_query_term'],
    'text':['txt_number_coverage','txt_stem_title_precision','txt_title_parts','txt_title_words'],
    'context':['ctx_best_other_title_jaccard','ctx_peer_term_price_difference'],
    'history':['title_past_gain','item_past_gain'],
    'history_context':['substitute_cheaper_fraction','viewed_max_title_similarity','viewed_nearest_price_distance'],
}

def proxy_rank(group, pct, lex, tri, sem):
    relevance=np.nan_to_num(.46*lex+.34*tri+.20*sem,nan=.5)
    proxy=.68*np.nan_to_num(pct,nan=.5)+.32*relevance
    starts=group_starts(group)
    sizes=np.diff(np.r_[starts,len(group)])
    order=np.lexsort((-proxy,group))
    rank=np.empty(len(group),dtype=np.int32)
    rank[order]=1+np.arange(len(group))-np.repeat(starts,sizes)
    return rank

def data(reader,rows,group):
    blocks=[reader.read(block,rows,columns) for block,columns in BLOCKS.items()]
    rank=proxy_rank(group,blocks[0][:,0],blocks[1][:,0],blocks[1][:,1],blocks[2][:,0])
    features=np.column_stack([*blocks,rank]).astype(np.float32)
    return rank,features

def pairs(features,left,right):
    a,b=features[left],features[right]
    return np.column_stack([b-a,a,b])

def train(root,mode):
    cache=root/'cache'
    load=lambda name:np.load(cache/(name+'.npy'),mmap_mode='r')
    days=load('day_train')
    rows=np.flatnonzero(days<3) if mode=='valid' else np.arange(len(days))
    y=load('y_train')[rows]
    group=load('g_train')[rows]
    starts=group_starts(group); sizes=np.diff(np.r_[starts,len(rows)])
    active=(np.maximum.reduceat(y,starts)>0)&(sizes>16)
    mask=np.repeat(active,sizes);rows,y,group=rows[mask],y[mask],group[mask]
    starts=group_starts(group);sizes=np.diff(np.r_[starts,len(rows)])
    ideal=idcg_for_groups(y,sizes)
    rank,features=data(Reader(root,'train'),rows,group)
    left=[];right=[];weights=[]
    for i,(start,size) in enumerate(zip(starts,sizes)):
        idx=np.arange(start,start+size)
        border=idx[(rank[idx]>=6)&(rank[idx]<=14)]; outside=idx[rank[idx]>16]
        a,b=np.nonzero(y[border,None]!=y[outside][None,:])
        if a.size:
            a,b=border[a],outside[b];left.extend(a);right.extend(b)
            weights.extend(np.abs(y[b].astype(float)-y[a])/ideal[i])
    left=np.asarray(left);right=np.asarray(right);weights=np.asarray(weights);weights/=weights.mean()
    model=lgb.LGBMClassifier(n_estimators=95,num_leaves=9,learning_rate=.045,min_child_samples=180,
                               reg_lambda=30,colsample_bytree=.85,n_jobs=1,random_state=2609,verbosity=-1)
    model.fit(pairs(features,left,right), y[right]>y[left],sample_weight=weights)
    print('training pairs',len(weights),'challenger wins',int((y[right]>y[left]).sum()),flush=True)
    return model.booster_

def predict(model,rows,rank,features,anchor):
    group,item=rows.group,rows.item
    starts=group_starts(group);sizes=np.diff(np.r_[starts,len(group)])
    z=standardize_by_query(group,anchor).clip(-5,5)
    ans=anchor.copy();swaps=0
    for n in np.unique(sizes[sizes>16]):
        groups=np.flatnonzero(sizes==n)
        for off in range(0,len(groups),128):
            grids=starts[groups[off:off+128],None]+np.arange(n)[None,:]
            order=np.lexsort((item[grids],-anchor[grids]),axis=1)
            sorted_idx=np.take_along_axis(grids,order,axis=1)
            border=sorted_idx[:,6:10]; outsiders=sorted_idx[:,10:]
            q,b=np.nonzero(rank[outsiders]>16)
            if not len(q): continue
            right=np.repeat(outsiders[q,b],4);left=border[q].ravel()
            raw=model.predict(pairs(features,left,right),raw_score=True,num_threads=1)
            raw+=.12*(z[right]-z[left]); eligible=raw>=logit(.58)
            value=np.where(eligible,(2*expit(raw)-1)/np.tile(np.log2(np.arange(8,12)),len(q)),-np.inf)
            qs=np.repeat(q,4)
            order=np.lexsort((right,left,-value,qs))
            first=order[group_starts(qs[order])]; first=first[eligible[first]]
            a,b=left[first],right[first];ans[a],ans[b]=anchor[b],anchor[a];swaps+=len(a)
    print('swapped',swaps,'of',len(starts),'queries',flush=True)
    return ans

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['valid','early','test']);stage=parser.parse_args().stage
    root=ROOT/'fold2' if stage=='early' else ROOT
    OUT.mkdir(exist_ok=True,parents=True)
    model=train(root,stage)
    split=Rows(stage);reader=Reader(root,'valid' if stage=='valid' else 'test')
    rank,features=data(reader,np.arange(len(split.group)),split.group)
    anchor=split.read_path(str(ROOT/f'v3/final_{stage}.npy'))
    p=predict(model,split,rank,features,anchor);np.save(OUT/f'pred_{stage}.npy',p)
    if stage=='valid':
        d3=Rows('d3');r,x=rank[d3.score_idx],features[d3.score_idx]
        for f in range(5):
            base=np.load(ROOT/f'v3/selection/shortlist/inc_fold{f}.npy');np.save(OUT/f'pred_fold{f}.npy',predict(model,d3,r,x,base))

if __name__=='__main__':main()
