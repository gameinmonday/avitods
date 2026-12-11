"""Reconstruct a buyer's recent price anchor from viewed listings in the current search."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from v72.category import baseline,experiment,compare,write

OUT=ROOT/'results_v79/price_anchor'
NAMES=['recent_budget','confirmed_last','without_decay']
SPEC={'primary':NAMES[0],'controls':NAMES[1:],'anchor':'V67 mean_cutoff, reconstructed using v72.category.baseline.',
      'hypothesis':'When a buyer has recently inspected a listing at a price away from their seven-day median, the latest visible inspected listing may better explain the price of the next unseen substitute. Prices used for inspected listings are their currently shown prices; their actual historical prices are unavailable.',
      'history':'Use only originally supplied pre-show history in each single query. Match a buyer logical category by equal user_logcat_views_7d, user_logcat_hours_since_view and user_logcat_median_view_price_7d in that search. At least two category views, positive prices and nonnegative known hours; offers receiving any correction must themselves have no prior view. Select the least elapsed time among viewed peers and average log price if times tie.',
      'equation':'K(p,c)=exp(-abs(log(p/c))/.55); correction=.13*(K(p,L)-K(p,M))*min(1,(n_views-1)/3)*min(1,abs(log(L/M))/.45)*exp(-hours_to_L/168)*exp(-max(hours_to_L-hours_to_last_logcat,0)/48). L is latest seen peer price, M is the supplied historical category median.',
      'controls_rule':'confirmed_last additionally requires abs(hours_to_L-hours_to_last_logcat)<=1 minute; without_decay omits both time-decay multipliers. No fitted parameters, predictions before candidate metrics.',
      'gate':'Primary: positive early D0-2 pooled gain, positive D3 and D4, at least 3/5 winning D3 folds, positive raw/V11-weighted pooled and late. Controls are diagnostic.'}


def corrections(group,a):
    price,seen,item_hours,count,cat_hours,median=(a[:,i].astype(float) for i in [1,8,10,9,12,13])
    valid=np.isfinite(price)&(price>0)&np.isfinite(median)&(median>0)&np.isfinite(count)&(count>=2)&np.isfinite(cat_hours)&(cat_hours>=0)
    ref=valid&(seen>0)&np.isfinite(item_hours)&(item_hours>=0)
    valid &= np.isin(group,np.unique(group[ref]))
    rows=np.flatnonzero(valid)
    values=np.zeros((len(group),3))
    if not len(rows):return values,{'matched_rows':0,'changed_searches':0,'confirmed_rows':0,'sources':0}
    identity=pd.MultiIndex.from_arrays([group[rows],count[rows],cat_hours[rows],median[rows]])
    code,uniques=pd.factorize(identity,sort=False);size=len(uniques);is_seen=ref[rows]
    last=np.full(size,np.inf)
    np.minimum.at(last,code[is_seen],item_hours[rows[is_seen]])
    select=is_seen&(item_hours[rows]==last[code]);k=code[select]
    ns=np.bincount(k,minlength=size);log_ref=np.zeros(size)
    np.divide(np.bincount(k,weights=np.log(price[rows[select]]),minlength=size),ns,out=log_ref,where=ns>0)
    subset=(seen[rows]==0)&(ns[code]>0)
    r=rows[subset]; cluster=code[subset]
    p=np.log(price[r]);m=np.log(median[r]);lp=log_ref[cluster];hours=last[cluster];gap=hours-cat_hours[r]
    weight=np.minimum(1.,(count[r]-1.)/3.)*np.minimum(1.,abs(lp-m)/.45)
    plain=.13*weight*(np.exp(-abs(p-lp)/.55)-np.exp(-abs(p-m)/.55))
    update=plain*np.exp(-hours/168.)*np.exp(-np.maximum(gap,0)/48.)
    verified=np.abs(gap)<=1./60.
    values[r,0]=update;values[r,1]=update*verified;values[r,2]=plain
    if not np.isfinite(values).all() or (np.abs(values)>.13000000001).any():raise ValueError('Invalid price anchor')
    change=np.abs(update)>1e-14
    return values,dict(matched_rows=int(len(r)),sources=int(select.sum()),affected_rows=int(change.sum()),
                       changed_searches=int(np.unique(group[r[change]]).size),confirmed_rows=int((change&verified).sum()))


def variants(b,a,base,v):
    v67,_=baseline(b,a,base,v)
    updates,coverage=corrections(b.d.group,a)
    write(OUT/f'coverage_{b.d.name}.json',coverage)
    return dict(v67=v67,**{name:v67+updates[:,i] for i,name in enumerate(NAMES)})


def check():
    # Three candidates from one category, two viewed in price order 2000→500, one unseen at 550.
    a=np.zeros((4,15)); q=np.array([0,0,0,1]); a[:,1]=[2000,500,550,550];a[:,8]=[1,1,0,0];a[:,9]=5
    a[:,10]=[60,6,np.nan,np.nan];a[:,12]=6;a[:,13]=1500
    x,stats=corrections(q,a);assert stats['changed_searches']==1 and (x[:2]==0).all() and (x[3]==0).all() and x[2,0]>0
    assert x[2,0]==x[2,1] and x[2,2]>x[2,0]
    a[2,13]=1200;assert not corrections(q,a)[0].any()


if __name__=='__main__':
    check();experiment('v79/price_anchor.py',SPEC,variants,OUT);compare(OUT,NAMES)
