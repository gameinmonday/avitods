"""Two-stage search reranker using a fixed lexical/pCTR shortlist and hard negatives."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from boost import group_sizes, idcg_for_groups
from evaluate import PreparedNDCG,standardize_by_query,paired_delta

BLOCKS={
'base': 'pctr pctr_z pctr_pct pctr_fraction_best pctr_group_median pctr_group_std price price_pct price_z item_age_days item_age_days_pct item_age_days_z category location_id user_known user_views_7d user_item_views_7d user_item_hours_since_view user_logcat_view_share_7d price_vs_user_logcat_median_7d abs_price_vs_user_logcat_median seen_item_share user_logcat_hours_since_view query_size relative_price_to_top_pctr',
'text': 'txt_query_words txt_title_words txt_idf_prefix_query_coverage txt_trigram_title_precision txt_number_coverage txt_model_coverage txt_title_caps_frac txt_stem_title_precision txt_query_len txt_title_new txt_first_query_word_position',
'relative': 'txt_idf_prefix_query_coverage_pct txt_trigram_jaccard_pct txt_trigram_title_precision_pct',
'context':'ctx_peer_term_pctr ctx_best_other_title_jaccard ctx_title_duplicate_fraction ctx_peer_term_price_difference ctx_top_quarter_term_lift',
'latent': 'latent_idf_mean_cos latent_worst_query_match',
'pretrained': 'navec_pool_cosine navec_query_maxsim navec_title_maxsim navec_worst_query_term navec_pool_pct navec_maxsim_pct',
'history': 'item_past_log_impressions item_past_gain title_past_gain query_title_past_gain',
'history_context': 'substitute_pctr_gap substitute_log_price_gap substitute_cheaper_fraction viewed_nearest_price_distance viewed_max_title_similarity user_budget_distance_percentile pctr_price_age_residual',
'offer_shape': 'posting_nearest_minutes price_nearest_other_log_gap price_smaller_match_fraction price_round_digits'
}
BLOCKS={name:cols.split() for name,cols in BLOCKS.items()}

class Reader:
    def __init__(self,root,source):
        self.cache=root/'cache'; self.root=root; self.source=source
        self.vmap=(np.flatnonzero(np.load(self.cache/'valid_mask.npy')) if source=='valid' else None)
    def read(self,block,rows,features):
        raw='test' if self.source=='test' else 'train'
        history_valid=self.source=='valid' and block=='history'
        if history_valid:raw='valid'
        idx=self.vmap[rows] if self.vmap is not None and not history_valid else rows
        p=self.root/'v2'/'cache' if block in ('history_context','offer_shape') else self.cache
        npy='X' if block=='base' else block
        fn='names.json' if block=='base' else block+'_names.json'
        names=json.loads((p/fn).read_text()); columns=[names.index(c) for c in features]
        x=np.load(p/f'{npy}_{raw}.npy',mmap_mode='r')
        res=np.empty((len(rows),len(features)),dtype=np.float32)
        for low in range(0,len(rows),65000):
            sub=idx[low:low+65000]
            res[low:low+len(sub)]=x[np.ix_(sub,columns)]
        del x
        return res

def competitive(group, rank, price, pct, rel, k):
    """Dominance and local alternatives among the actual shortlist competitors."""
    sizes=group_sizes(group)
    starts=np.r_[0,sizes.cumsum()[:-1]]
    out=np.zeros((len(rank),7),dtype=np.float32)
    for n in np.unique(sizes):
        ss=starts[sizes==n]
        for lo in range(0,len(ss),256):
            sample=ss[lo:lo+256,None]+np.arange(n)
            r=rel[sample]; p=pct[sample]; c=price[sample]
            peer=rank[sample][:,None,:]<=k
            peer=peer&(~np.eye(n,dtype=bool)[None,:,:])
            count=np.maximum(1,peer.sum(axis=2))
            pdiff=p[:,None,:]-p[:,:,None]
            rdiff=r[:,None,:]-r[:,:,None]
            cdiff=c[:,None,:]-c[:,:,None]
            better=peer&(pdiff>0)&(rdiff>0)
            out[sample,0]=better.sum(axis=2)/count
            out[sample,1]=(better&(cdiff<=0)).sum(axis=2)/count
            out[sample,2]=(peer&(pdiff<0)&(rdiff<0)&(cdiff>=0)).sum(axis=2)/count
            near=peer&(rdiff>=-.12)
            alt_price=np.min(np.where(near,cdiff,np.inf),axis=2)
            out[sample,3]=np.where(np.isfinite(alt_price),np.clip(-alt_price,-8,8),np.nan)
            near&=(cdiff<=.3)
            alt_score=np.max(np.where(near,pdiff,-np.inf),axis=2)
            out[sample,4]=np.where(np.isfinite(alt_score),-alt_score,np.nan)
            out[sample,5]=(peer&(np.abs(cdiff)<.35)&(np.abs(rdiff)<.12)).sum(axis=2)/count
            out[sample,6]=(peer&(rdiff>.05)&(cdiff<0)).sum(axis=2)/count
    return out

def samples(reader,rows,group,labels,k,tail):
    base=reader.read('base',rows,['pctr','pctr_pct','pctr_z','price'])
    lexical=reader.read('relative',rows,['txt_idf_prefix_query_coverage_pct','txt_trigram_jaccard_pct'])
    semantic=reader.read('pretrained',rows,['navec_maxsim_pct'])
    price=np.log1p(np.nan_to_num(base[:,3],nan=0).clip(0,1e12))
    relevance=np.nan_to_num(.46*lexical[:,0]+.34*lexical[:,1]+.20*semantic[:,0],nan=.5)
    pct=np.nan_to_num(base[:,1],nan=.5)
    proxy=.68*pct+.32*relevance
    starts=np.r_[0,1+np.flatnonzero(group[:-1]!=group[1:])]
    sizes=np.diff(np.r_[starts,len(group)])
    order=np.lexsort((-proxy,group))
    rank=np.empty(len(rows),dtype='int32')
    rank[order]=1+np.arange(len(rows))-np.repeat(starts,sizes)
    keep=rank<=k
    pi=np.ones(len(rows),dtype=np.float32)
    if labels is not None and tail:
        # Keep every positive. Keep a reproducible 35% sample of tail negatives;
        # use its inverse inclusion probability in the sampled-softmax denominator.
        outside=~keep
        rnd=np.random.default_rng(479).random(len(rows))
        pi[outside & (labels==0)]=.35
        keep |= (labels>0)|(rnd<.35)
    ix=np.flatnonzero(keep)
    if labels is not None:
        selected_y=labels[ix]; groups=group_sizes(group[ix])
        active=np.maximum.reduceat(selected_y,np.r_[0,groups.cumsum()[:-1]])>0
        ix=ix[np.repeat(active & (groups>1),groups)]
    out_rows=rows[ix]
    names=[]; chunks=[]
    for b,cols in BLOCKS.items():
        chunks.append(reader.read(b,out_rows,cols)); names.extend(cols)
    stats=competitive(group,rank,price,pct,relevance,k)
    krow=np.minimum(starts+k-1,starts+sizes-1)
    tenth=np.minimum(starts+9,starts+sizes-1)
    threshold=proxy[order[krow]]; cut10=proxy[order[tenth]]
    additional=np.column_stack([proxy[ix],rank[ix],relevance[ix]-pct[ix],proxy[ix]-np.repeat(threshold,sizes)[ix],
               proxy[ix]-np.repeat(cut10,sizes)[ix],stats[ix]])
    chunks.append(additional.astype('float32'))
    names += ['stage1_proxy','stage1_rank','semantic_minus_pct','gap_shortlist_floor','gap_stage1_tenth',
              'peer_dominance','cheaper_peer_dominance','candidate_dominance','best_similar_price_gap',
              'best_affordable_pctr_gap','near_alternative_share','cheaper_semantic_share']
    x=np.concatenate(chunks,axis=1)
    z=np.nan_to_num(base[ix,2]).clip(-4,5)
    prior=np.column_stack([np.log(np.nan_to_num(base[ix,0]).clip(.0005,.99)),pct[ix],z,relevance[ix]])
    return ix,x,prior,pi[ix],names

def cal_prior(prior,gains,groups,pi):
    starts=np.r_[0,groups.cumsum()[:-1]]
    counts=np.repeat(np.add.reduceat(gains,starts),groups)
    log_pi=np.log(pi)
    def prob(score):
        score=score-log_pi
        exp=np.exp(score-np.repeat(np.maximum.reduceat(score,starts),groups))
        return exp/np.repeat(np.add.reduceat(exp,starts),groups)
    def loss(c):
        p=prob(prior@c)
        yloss=-np.dot(gains,np.log(np.maximum(p,1e-32)))/len(groups)
        grad=prior.T@(counts*p-gains)/len(groups)
        return yloss+.0005*(c@c),grad+.001*c
    return minimize(loss,np.zeros(prior.shape[1]),jac=True,method='L-BFGS-B').x

def rerank(anchor,pred,short,group):
    # Keep anchor scores for remaining candidates. Recalibrate candidate score
    # scale to the former anchor scores within the same shortlist and request.
    g=group[short]; sizes=group_sizes(g); starts=np.r_[0,sizes.cumsum()[:-1]]
    a=anchor[short]
    am=np.add.reduceat(a,starts)/sizes
    pm=np.add.reduceat(pred,starts)/sizes
    ac=a-np.repeat(am,sizes); pc=pred-np.repeat(pm,sizes)
    scale=np.sqrt(np.add.reduceat(ac*ac,starts)/(np.add.reduceat(pc*pc,starts)+1e-10))
    ans=anchor.copy()
    ans[short]=np.repeat(am,sizes)+pc*np.repeat(scale,sizes)
    return ans

def run(args):
    out=HERE/'shortlist';out.mkdir(exist_ok=True)
    root=ROOT/'fold2' if args.mode=='early' else ROOT
    C=root/'cache'; load=lambda n:np.load(C/(n+'.npy'),mmap_mode='r')
    days=load('day_train')
    y=load('y_train'); g=load('g_train')
    use=days<3 if args.mode=='valid' else np.ones(len(y),dtype=bool)
    rows=np.flatnonzero(use)
    sizes=group_sizes(g[rows]); starts=np.r_[0,sizes.cumsum()[:-1]]
    active=np.maximum.reduceat(y[rows],starts)>0
    rows=rows[np.repeat(active & (sizes>1),sizes)]
    training=Reader(root,'train')
    ix,x,prior,pi,names=samples(training,rows,g[rows],y[rows],args.k,args.loss=='sampled')
    select=rows[ix]; groups=group_sizes(g[select]); yy=y[select]
    ideal=idcg_for_groups(yy,groups)
    gain=yy/np.repeat(ideal,groups)
    coef=cal_prior(prior,gain,groups,pi)
    init=prior@coef
    print('training',len(x),len(groups),'coef',coef,flush=True)
    params=dict(objective='lambdarank',label_gain=[0,1,2,3],lambdarank_truncation_level=11,
                num_leaves=args.leaves,learning_rate=.055,lambda_l2=25,
                min_data_in_leaf=285,bagging_fraction=.86,bagging_freq=1,
                feature_fraction=.84,seed=911,num_threads=1,max_bin=95,force_col_wise=True,verbosity=-1,
                cat_smooth=30,max_cat_threshold=24)
    ds=lgb.Dataset(x,label=yy,group=groups,init_score=init,feature_name=names,
                   categorical_feature=['category','location_id'],params=params)
    ds.construct(); del x;gc.collect()
    if args.loss=='sampled':
        starts=np.r_[0,groups.cumsum()[:-1]]; total=np.repeat(np.add.reduceat(gain,starts),groups)
        log_pi=np.log(pi)
        def objective(raw,_):
            s=raw-log_pi
            exp=np.exp(s-np.repeat(np.maximum.reduceat(s,starts),groups))
            p=exp/np.repeat(np.add.reduceat(exp,starts),groups)
            return total*p-gain,np.maximum(total*p*(1-p),1e-7)
        params['objective']=objective
    model=lgb.train(params,ds,num_boost_round=args.rounds)
    del ds;gc.collect()
    src='valid' if args.mode=='valid' else 'test'
    if src=='valid':q=load('g_train')[load('valid_mask')]
    else:q=load('g_test')
    reader=Reader(root,src)
    ar=np.load(HERE/f'baseline_{args.mode}.npy').astype('float64')
    assert len(ar)==len(q)
    sizes=group_sizes(q); starts=np.r_[0,sizes.cumsum()[:-1]]
    scores=np.empty(len(q),dtype='float64')
    raw=np.full(len(q),np.nan,dtype='float64') if args.mode=='valid' else None
    for lo in range(0,len(starts),3500):
        a=starts[lo]; hi=lo+3500; b=starts[hi] if hi<len(starts) else len(q)
        rr=np.arange(a,b)
        ix,x,prior,_,_=samples(reader,rr,q[rr],None,args.k,False)
        p=model.predict(x,num_threads=1)+prior@coef
        scores[rr]=rerank(ar[rr],p,ix,q[rr])
        if raw is not None:
            raw[rr[ix]]=p
    assert np.isfinite(scores).all()
    np.save(out/f'{args.tag}_{args.mode}.npy',scores)
    if args.mode=='valid':
        np.save(out/f'{args.tag}_raw_valid.npy',raw)
        vm=load('valid_mask'); mask=days[vm]==3; real=np.flatnonzero(days==3)
        met=PreparedNDCG(g[real],load('item_train')[real],y[real])
        v=scores[mask]; a=ar[mask]; ref=met.per_query(a)
        report={}
        for w in (0.,.10,.25,.5,.75,1.):
            rr=met.per_query((1-w)*a+w*v)
            report[w]=dict(ndcg=float(np.nanmean(rr)),paired=paired_delta(rr,ref))
        print('day3',report,flush=True)
        (out/f'{args.tag}.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['valid','early','test'],default='valid')
    p.add_argument('--tag',required=True)
    p.add_argument('--k',type=int,default=16)
    p.add_argument('--rounds',type=int,default=85)
    p.add_argument('--leaves',type=int,default=15)
    p.add_argument('--loss',choices=['lambda','sampled'],default='lambda')
    run(p.parse_args())
