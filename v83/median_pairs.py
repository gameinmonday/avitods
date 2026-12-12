"""Infer the distribution of two historical prices from their supplied midpoint and current comparable offers."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from v81.window import changes,baseline,experiment,compare,write
from v19.bench import details
OUT=ROOT/'results_v83/median_pairs'
NAMES=['pair_posterior','exact_pairs','unconditioned']
SPEC={'primary':NAMES[0],'controls':NAMES[1:],'anchor':'Frozen V81 two_days on V67 mean_cutoff. Match both archived per-query metrics.',
      'hypothesis':'For exactly two historical category views with observed prices, their arithmetic midpoint is the supplied median M. Without a visible previously viewed listing, use the price distribution of other current category peers and this constraint to infer plausible historical price alternatives.',
      'eligibility':'One search, exactly two views, positive finite median and prices, identical category-history count, time and median signature, no previously viewed listing in this signature, and at least six currently priced comparable listings. The time field only identifies identical signatures. No age, day, price history or actions are used as predictors.',
      'estimate':'Each pair of distinct peer rows (u,v), both different from scored i, has weight exp(-abs(log((u+v)/(2*M)))/.035) for distance <=.15. Treat both latent historical prices symmetrically. K(i,u)=exp(-abs(log(i/u))/.55). Compare expected K to K(i,M). Shrink by e/(e+4) where e is the total weight of unordered pairs. Center shifts within the current logical-category subgroup and clip .16 times the centered change to +/- .12.',
      'controls_rule':'Exact pairs use the same method with midpoint equal to M (absolute tolerance .01, relative 1e-6). Unconditioned uses the mean K to other individual peers with the primary reliability, ignoring the price-pair midpoint constraint in its prior.',
      'assumptions':'Current assortment approximates the historic assortment. Missing historical prices or two views of the same listing can change interpretation of the aggregate median. The exercise reconstructs a distribution, not a known past price.',
      'gate':'Primary must improve early D0-2, D3 (at least three of five folds), D4, pooled and late under raw and fixed V11 odds, vs V81. Secondary reference V67. Reused validation dates.'}


def group_values(price,median):
    n=len(price)
    midpoint=.5*(price[:,None]+price)/median
    dist=abs(np.log(midpoint));soft=np.exp(-dist/.035)*(dist<=.15)
    exact=np.isclose(midpoint*median,median,atol=.01,rtol=1e-6).astype(float)
    logprice=np.log(price);K=np.exp(-abs(logprice[:,None]-logprice)/.55)
    anchor=np.exp(-abs(logprice-np.log(median))/.55)
    result=np.zeros((n,3));reliability=None
    for j,weight in enumerate([soft,exact]):
        np.fill_diagonal(weight,0.)
        # Exclude i as either endpoint: all edges incident to i are removed.
        marginal=weight.sum(axis=0)[None,:]-weight
        np.fill_diagonal(marginal,0.)
        den=marginal.sum(axis=1);mass=.5*den
        e=np.divide((marginal*K).sum(axis=1),den,out=anchor.copy(),where=den>0)
        r=mass/(4.+mass)
        result[:,j]=r*(e-anchor)
        if j==0:reliability=r
    result[:,2]=reliability*((K.sum(axis=1)-1.)/(n-1)-anchor)
    # When an item has no pair support, leave its own score unchanged; redistribute
    # a constant over the subgroup by the same row reliabilities.
    for j,weight in enumerate([soft,exact,soft]):
        mass=.5*np.maximum(weight.sum()-2*weight.sum(axis=1),0.)
        r=mass/(4.+mass)
        if r.sum()>0:
            result[:,j]-=r*(result[:,j].sum()/r.sum())
    return np.clip(.16*result,-.12,.12),int((reliability>.5).sum())


def infer(q,a):
    price=a[:,1].astype(float);view=a[:,8];count=a[:,9];stamp=a[:,12];median=a[:,13]
    ids=np.flatnonzero((count==2)&np.isfinite(median)&(median>0)&np.isfinite(stamp)&(stamp>=0))
    updates=np.zeros((len(q),3));n_groups=n_rows=n_strong=0
    if len(ids):
        cid,_=pd.factorize(pd.MultiIndex.from_arrays([q[ids],stamp[ids],median[ids]]),sort=False)
        order=np.argsort(cid,kind='stable');ids=ids[order];cid=cid[order]
        starts=np.r_[0,np.flatnonzero(np.diff(cid))+1];ends=np.r_[starts[1:],len(cid)]
        for lo,hi in zip(starts,ends):
            ix=ids[lo:hi]
            if len(ix)<6 or (view[ix]>0).any():continue
            ix=ix[(view[ix]==0)&np.isfinite(price[ix])&(price[ix]>0)]
            if len(ix)<6:continue
            local,strong=group_values(price[ix],float(median[ix[0]]))
            updates[ix]=local;n_groups+=1;n_rows+=len(ix);n_strong+=strong
    assert np.isfinite(updates).all()
    return updates,{'eligible_subgroups':n_groups,'eligible_rows':n_rows,'rows_reliability_above_half':n_strong,
                    'affected':{name:int((abs(updates[:,j])>1e-14).sum()) for j,name in enumerate(NAMES)}}


def variants(b,a,base,v):
    v67,_=baseline(b,a,base,v);chg,_=changes(b.d.group,a);v81=v67+chg['two_days']
    z,coverage=infer(b.d.group,a)
    if np.any((chg['two_days']!=0)&np.any(z!=0,axis=1)):raise ValueError('Visible-view and latent extensions overlap')
    write(OUT/f'coverage_{b.d.name}.json',coverage)
    return {'v67':v67,'v81':v81,**{name:v81+z[:,j] for j,name in enumerate(NAMES)}}


def report():
    x=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    ref=pd.read_csv(ROOT/'results_v81/window/per_query.csv.gz',usecols=['query_index','two_days'],float_precision='round_trip').set_index('query_index')
    np.testing.assert_allclose(x.v81,ref.loc[x.query_index,'two_days'],atol=2e-15,rtol=0)
    stats={}
    for key in NAMES:
        row=details(x.drop(columns='v15').rename(columns={'v81':'v15',key:'candidate'}))
        stats[key]=json.loads(json.dumps(row).replace('v15','v81'))
        print(key,'vs V81',[round(d['vs_v15']['mean']*1e6) for d in row['days'].values()],row['fold_wins'],row['all']['vs_v15'],row['late']['weighted_vs_v15'],flush=True)
    write(OUT/'against_v81.json',stats)


def selfcheck():
    # Symmetric choices are exact midpoint pairs. The scored row cannot be used
    # in a pair with the complementary 1900 listing if its only mate is itself.
    p=np.array([100.,1900.,130.,140.,150.,160.]);v,_=group_values(p,1000.)
    assert v[0,1]==0 and v[1,1]==0
    q=np.array([0]*6+[1]*6);a=np.zeros((12,15));a[:,1]=np.tile([500,500,1500,1500,900,1000],2);a[:,9]=2;a[:,12]=12;a[:,13]=1000;a[7,8]=1
    updates,_=infer(q,a);assert not updates[6:].any() and np.any(updates[:6])


if __name__=='__main__':
    selfcheck();experiment('v83/median_pairs.py',SPEC,variants,OUT);compare(OUT,NAMES);report()
