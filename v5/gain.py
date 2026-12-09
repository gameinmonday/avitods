"""Estimate expected IDCG-normalized gain with separate action, contact and mark heads."""
import argparse
import gc
import json
from pathlib import Path
import resource
import sys
import time

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from boost import group_sizes, idcg_for_groups
from evaluate import PreparedNDCG
from v3.shortlist import Reader, BLOCKS

SETTINGS = {
    'action': dict(objective='binary', rounds=190, num_leaves=15, learning_rate=.045,
                   min_data_in_leaf=400, lambda_l2=35),
    'contact': dict(objective='binary', rounds=65, num_leaves=7, learning_rate=.045,
                    min_data_in_leaf=180, lambda_l2=20),
    'fractional_gain': dict(objective='cross_entropy', rounds=85, num_leaves=7, learning_rate=.05,
                           min_data_in_leaf=220, lambda_l2=18),
}
CONTEXT = ['prior_action_probability','prior_competitor_mass','prior_competitor_dispersion',
           'prior_strongest_competitor','prior_no_competing_action','prior_competitor_relevance',
           'prior_candidate_mass_share']
RAW_NAMES = [c for cols in BLOCKS.values() for c in cols]

def read_features(reader,rows):
    x=np.empty((len(rows),len(RAW_NAMES)+len(CONTEXT)),dtype=np.float32)
    pos=0
    for block,cols in BLOCKS.items():
        x[:,pos:pos+len(cols)]=reader.read(block,rows,cols)
        pos+=len(cols)
    return x

def prior_design(x):
    def col(name):
        return x[:,RAW_NAMES.index(name)]
    semantic = np.nan_to_num(.46*col('txt_idf_prefix_query_coverage_pct')+
                             .34*col('txt_trigram_jaccard_pct')+.20*col('navec_maxsim_pct'),nan=.5)
    features = np.column_stack([
        np.ones(len(x),dtype=np.float32),
        np.log(np.nan_to_num(col('pctr')).clip(.0005,.99)),
        np.nan_to_num(col('pctr_pct'),nan=.5),
        np.nan_to_num(col('pctr_z')).clip(-4,5),
        semantic,
        np.log(np.nan_to_num(col('query_size'),nan=1).clip(1,500)),
        np.log1p(np.nan_to_num(col('user_views_7d')).clip(0,100000))*.25,
        np.log(np.nan_to_num(col('pctr_group_median')).clip(.0005,.99))
    ]).astype('float64')
    return features,semantic

def fit_prior(design,is_action):
    n=len(design)
    ridge=np.full(design.shape[1],1e-5);ridge[0]=0
    def loss_grad(coef):
        raw=design@coef
        loss=(np.logaddexp(0,raw).sum()-np.dot(is_action,raw))/n
        grad=design.T@(expit(raw)-is_action)/n
        return float(loss + .5*np.dot(ridge,coef**2)),grad+ridge*coef
    init=np.zeros(design.shape[1]);init[0]=logit(is_action.mean())
    result=minimize(loss_grad,init,jac=True,method='L-BFGS-B',options={'maxiter':120,'ftol':1e-11})
    if not result.success:
        raise RuntimeError(f'action-prior calibration failed: {result.message}')
    return result.x

def add_context(x,groups,semantic,raw):
    p=expit(raw).clip(1e-8,1-1e-8)
    starts=np.r_[0,groups.cumsum()[:-1]]
    def total(value):
        return np.repeat(np.add.reduceat(value,starts),groups)
    mass=total(p)
    other=mass-p
    n=np.repeat(groups-1,groups)
    variance=np.maximum(0,(total(p*p)-p*p)/np.maximum(1,n)-(other/np.maximum(1,n))**2)
    high=np.repeat(np.maximum.reduceat(p,starts),groups)
    high_count=total((p==high).astype('int32'))
    second=np.repeat(np.maximum.reduceat(np.where(p==high,0,p),starts),groups)
    rival=np.where((p==high)&(high_count==1),second,high)
    unused=np.log1p(-p)
    comp_rel=(total(p*semantic)-p*semantic)/np.maximum(other,1e-12)
    start=len(RAW_NAMES)
    for j,value in enumerate((p,other,np.sqrt(variance),rival,np.exp(total(unused)-unused),comp_rel,p/mass)):
        x[:,start+j]=value

def fit_head(name,x,y,margin,names):
    params=dict(SETTINGS[name])
    rounds=params.pop('rounds')
    params.update(max_bin=95,num_threads=1,force_col_wise=True,verbosity=-1,seed=521,
                  feature_fraction=.84,bagging_fraction=.88,bagging_freq=1,
                  cat_smooth=32,cat_l2=12,max_cat_threshold=24,
                  feature_pre_filter=False,metric='None')
    data=lgb.Dataset(x,label=y,init_score=margin,feature_name=names,
                     categorical_feature=['category','location_id'],params=params)
    model=lgb.train(params,data,num_boost_round=rounds)
    print('head',name,'rows',len(y),'rounds',rounds,flush=True)
    return model

def constant_margin(labels):
    return float(logit(np.clip(np.mean(labels),1e-5,1-1e-5)))

def run(mode):
    t=time.monotonic()
    out=HERE/'gain';out.mkdir(exist_ok=True,parents=True)
    root=ROOT/'fold2' if mode=='early' else ROOT
    cache=root/'cache';read=lambda name:np.load(cache/(name+'.npy'),mmap_mode='r')
    all_y=read('y_train');all_g=read('g_train')
    rows=np.flatnonzero(read('day_train')<3) if mode=='valid' else np.arange(len(all_y))
    y=all_y[rows];groups=group_sizes(all_g[rows])
    names=RAW_NAMES+CONTEXT
    x=read_features(Reader(root,'train'),rows)
    design,sem=prior_design(x)
    is_action=(y>0).astype('float64')
    coef=fit_prior(design,is_action)
    raw=design@coef
    del design
    add_context(x,groups,sem,raw)
    action=fit_head('action',x,is_action,raw,names)
    active=y>0
    # Retain exact full-query IDCG before restricting to rows with actions.
    ideal=np.repeat(idcg_for_groups(y,groups),groups)
    marked=(y[active]/ideal[active]).astype('float64')
    contact_label=(y[active]==3).astype('float64')
    act_x=x[active]
    del x,is_action,raw
    gc.collect()
    contact_base=constant_margin(contact_label)
    contact=fit_head('contact',act_x,contact_label,np.full(len(act_x),contact_base),names)
    mark_base=np.array([constant_margin(marked[contact_label==b]) for b in (0,1)])
    with_mark=np.column_stack([act_x,contact_label.astype('float32')])
    mark=fit_head('fractional_gain',with_mark,marked,mark_base[contact_label.astype('int32')],
                  names+['hypothetical_contact'])
    del act_x,with_mark,ideal
    gc.collect()
    source='valid' if mode=='valid' else 'test'
    g=all_g[read('valid_mask')] if source=='valid' else read('g_test')
    sizes=group_sizes(g);starts=np.r_[0,sizes.cumsum()[:-1]]
    reader=Reader(root,source)
    prediction=np.empty(len(g),dtype=np.float32)
    for q in range(0,len(sizes),2200):
        hi=min(q+2200,len(sizes))
        rows=np.arange(starts[q],starts[hi] if hi<len(sizes) else len(g))
        h=read_features(reader,rows)
        design,sem=prior_design(h);raw=design@coef
        add_context(h,sizes[q:hi],sem,raw)
        p_action=expit(raw+action.predict(h,raw_score=True,num_threads=1))
        p_contact=expit(contact_base+contact.predict(h,raw_score=True,num_threads=1))
        h_mark=np.column_stack([h,np.zeros(len(h),dtype='float32')])
        m_click=expit(mark_base[0]+mark.predict(h_mark,raw_score=True,num_threads=1))
        h_mark[:,-1]=1
        m_contact=expit(mark_base[1]+mark.predict(h_mark,raw_score=True,num_threads=1))
        prediction[rows]=p_action*((1-p_contact)*m_click+p_contact*m_contact)
    assert np.isfinite(prediction).all() and (prediction>0).all() and (prediction<=1).all()
    np.save(out/f'pred_{mode}.npy',prediction)
    info=dict(mode=mode,heads=SETTINGS,n_train=len(y),n_queries=len(groups),n_action=int(active.sum()),
              n_contact=int(contact_label.sum()),prior_coef=coef.tolist(),mark_intercepts=mark_base.tolist(),
              max_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              elapsed_sec=round(time.monotonic()-t,1))
    if mode=='valid':
        vm=read('valid_mask');days=read('day_train');d3=days[vm]==3;idx=np.flatnonzero(days==3)
        met=PreparedNDCG(all_g[idx],read('item_train')[idx],all_y[idx])
        info['day3_standalone']=met.mean(prediction[d3])
    print(info,flush=True)
    (out/f'fit_{mode}.json').write_text(json.dumps(info,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['valid','early','test'])
    run(parser.parse_args().mode)
