"""Learn a within-day pCTR history correction from strictly earlier impressions of each listing."""
import argparse
import gc
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import group_starts
from v9.history_shift import keys
from v15.metric_boundary import Boundary
from v19 import bench

OUT=ROOT/'results_v20/past'
HIST=('raw_change','raw_magnitude','rank_change','rank_magnitude','raw_fast','rank_fast',
      'raw_user','rank_user','raw_burst','rank_burst')
SPEC={'name':'within_day_item_last_pctr','features':list(HIST),
      'clock':'Separate item/day state. Last strictly smaller observed item_age_days bucket, source float32 retains ties, including merged original times. All equal-age rows receive identical previous-bucket state. Earlier bucket pCTR/rank averaged. No cross-day carry or previous-group model scores/labels.',
      'changes':'Current minus previous bucket: clipped raw pCTR logit difference and pCTR percentile difference. Exponential time kernel with 30 minute scale, equality of positive user_views_7d to every row in previous bucket, log cumulative earlier exposure count capped at four.',
      'train':'Query softmax over normalized linear target/IDCG; complete active queries with at least one earlier impression. Smooth current-only numerical/text nuisance predictors and 10 temporal features. L2 penalties 5 and 20, respectively. Fixed .30 of fitted history term, clipped to ±.25 V15 units.',
      'windows':'D0,D1 anchor. D2 fit D0. D3 and D4 common model fit D0–1 to preserve 24h maturity and avoid any contact with late labels. Competition test fit D0–4 only.',
      'release':'Positive individual D2,D3,D4 vs V15, primary V11 shifted late/all positive and at least three winning D3 folds. No tuning on this diagnostic.'}


def load(name):
    return np.load(ROOT/'cache'/f'{name}.npy',mmap_mode='r',allow_pickle=False)


def history(item,age,pctr,pct,views):
    """One day's data only. Prefix grouped by listing age, independent of raw row order."""
    out=np.zeros((len(item),len(HIST)),dtype=np.float32)
    observed=np.isfinite(age)&np.isfinite(pctr)&np.isfinite(pct)
    eligible=np.flatnonzero(observed)
    if len(eligible)==0:
        return out,0
    order=eligible[np.lexsort((age[eligible],item[eligible]))]
    ids=item[order]; ts=age[order]
    breaks=np.r_[0,np.flatnonzero((ids[1:]!=ids[:-1])|(ts[1:]!=ts[:-1]))+1]
    ends=np.r_[breaks[1:],len(order)];sz=ends-breaks
    order_bucket=np.repeat(np.arange(len(breaks),dtype=np.int32),sz)
    prev=order_bucket-1
    repeat=(prev>=0)&(ids==ids[breaks[np.maximum(prev,0)]])
    rows=order[repeat]; last=prev[repeat]; dest=order_bucket[repeat]
    def avg(values):
        return np.add.reduceat(values[order].astype(float),breaks)/sz
    def logits(values):
        values=np.clip(values,1e-4,1-1e-4)
        return np.log(values)-np.log1p(-values)
    gap=(age[rows].astype(float)-ts[breaks[last]].astype(float))*1440.
    if (gap<=0).any(): raise ValueError('Previous impression is not strictly earlier')
    delta_raw=np.clip(logits(pctr[rows])-logits(avg(pctr)[last]),-3,3)
    delta_rank=pct[rows]-avg(pct)[last]
    v=np.where(np.isfinite(views[order]),views[order],-1)
    minv,maxv=np.minimum.reduceat(v,breaks),np.maximum.reduceat(v,breaks)
    same=(views[rows]>0)&(minv[last]==maxv[last])&(views[rows]==minv[last])
    fast=np.exp(-gap/30.)
    item_starts=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1]
    first=np.repeat(item_starts,np.diff(np.r_[item_starts,len(ids)]))
    num_previous=breaks[dest]-first[breaks[dest]]
    exposure=np.minimum(np.log1p(num_previous)/np.log(5.),1.)
    out[rows]=np.column_stack([delta_raw,abs(delta_raw),delta_rank,abs(delta_rank),delta_raw*fast,delta_rank*fast,
                               delta_raw*same,delta_rank*same,delta_raw*exposure,delta_rank*exposure])
    return out,len(rows)


def verify_clock():
    ids=np.array([9,9,9,9,6]); age=np.array([.1,.2,.2,.3,.2]); p=np.array([.1,.3,.4,.5,.5]);v=np.ones(5)
    h,n=history(ids,age,p,p,v); assert n==3 and not h[[0,4]].any()
    modified=p.copy();modified[3]=.8
    np.testing.assert_array_equal(history(ids,age,modified,p,v)[0][[0,1,2,4]],h[[0,1,2,4]])
    modified=p.copy();modified[2]=.8
    np.testing.assert_array_equal(history(ids,age,modified,p,v)[0][[0,1,4]],h[[0,1,4]])
    previous_bucket=(.3+.4)/2
    np.testing.assert_allclose(h[3,2],.5-previous_bucket,atol=1e-7)


class Source:
    def __init__(self,part):
        self.days=load(f'day_{part}'); self.group=load(f'g_{part}'); self.X=load(f'X_{part}')
        self.rel=load(f'relative_{part}');self.item=keys(part)
        self.names=json.loads((ROOT/'cache/names.json').read_text())

    def temporal(self,day):
        idx=np.flatnonzero(self.days==day)
        cols=[self.names.index(col) for col in ('item_age_days','pctr','pctr_pct','user_views_7d')]
        age,pctr,pct,views=self.X[np.ix_(idx,cols)].T
        feats,num=history(self.item[idx],age,pctr,pct,views)
        return idx,feats,num

    def control(self,idx):
        cols=['pctr','pctr_pct','pctr_z','price_pct','item_age_days_pct','price_vs_user_logcat_median_7d','user_item_views_7d','user_known']
        p,r,z,price,age,budget,seen,known=self.X[np.ix_(idx,[self.names.index(c) for c in cols])].T
        r=np.clip(r,0,1);z=np.clip(z,-4,4);budget=np.clip(budget,-4,4)
        stem=self.rel[idx,4];tri=self.rel[idx,2]  # Corpus-independent current query/title matches.
        return np.nan_to_num(np.column_stack([np.log(np.clip(p,.0001,1)),r,r**2,z,z**2,p,price,price**2,
            age,age**2,budget,abs(budget),np.log1p(np.clip(seen,0,50)),known,stem,tri,r*stem,r*tri,r*price]),nan=0.,posinf=0.,neginf=0.)


def train_one(src,day,y):
    idx,h,_=src.temporal(day);grp=src.group[idx];starts=group_starts(grp);sizes=np.diff(np.r_[starts,len(grp)])
    target=y[idx]
    contact=np.add.reduceat((target==3).astype(np.int32),starts)
    pos=np.add.reduceat((target>0).astype(np.int32),starts)
    d=np.r_[0,np.cumsum(1/np.log2(2+np.arange(10)))]
    idcg=2*d[np.minimum(10,contact)]+d[np.minimum(10,pos)]
    keep=(idcg>0)&np.logical_or.reduceat(np.any(h!=0,axis=1),starts)
    take=np.repeat(keep,sizes); retained=idx[take]
    target=target[take]/np.repeat(idcg[keep],sizes[keep]); X=np.column_stack([src.control(retained),h[take]]).astype(float)
    return X,target,sizes[keep]


def fit(src,days):
    # Only training days passed into this function have mature labels.
    y=load('y_train'); sets=[train_one(src,d,y) for d in days]
    X,weight,sizes=[np.concatenate(values) for values in zip(*sets)]
    starts=np.r_[0,np.cumsum(sizes)[:-1]]; mass=np.add.reduceat(weight,starts); repmass=np.repeat(mass,sizes)
    penalty=np.full(X.shape[1],5.);penalty[-len(HIST):]=20.
    def loss(w):
        score=X@w
        score-=np.repeat(np.maximum.reduceat(score,starts),sizes)
        exp=np.exp(score);n=np.add.reduceat(exp,starts)
        value=mass@np.log(n)-weight@score+.5*penalty@(w*w)
        grad=X.T@(expmass(exp,n)-weight)+penalty*w
        return float(value),grad
    def expmass(e,n):
        return repmass*e/np.repeat(n,sizes)
    opt=minimize(loss,np.zeros(X.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':160,'ftol':1e-10,'gtol':1e-5})
    if not np.isfinite(opt.x).all() or not opt.success:
        raise ValueError(f'Could not fit conditional model: {opt.message}')
    return {'days':list(days),'n_active_queries':len(starts),'n_train_rows':len(weight),'iterations':opt.nit,
            'weights':dict(zip(HIST,opt.x[-len(HIST):].tolist()))}


def correct(feat,model):
    w=np.array([model['weights'][name] for name in HIST])
    return np.clip(.30*(feat@w),-.25,.25)


def experiment():
    OUT.mkdir(exist_ok=True,parents=True)
    recipe=OUT/'choice.json'
    if recipe.is_file() and json.loads(recipe.read_text())!=SPEC: raise ValueError('Frozen recipe differs')
    bench.write(recipe,SPEC);verify_clock()
    src=Source('train'); reference=bench.reference(); frames=[]; details={}
    for d in range(5):
        if d in (2,3):
            which=[0] if d==2 else [0,1]
            model=fit(src,which);bench.write(OUT/f'model_d{d}.json',model)
        b=Boundary(d,labels=True);v15=b.predict(.25)[0]
        idx,h,n=src.temporal(d); np.testing.assert_array_equal(idx,b.d.rows)
        correction=np.zeros(len(v15)) if d<2 else correct(h,model)
        frame=bench.frame(b,{'past_pctr':v15+correction},reference);frames.append(frame)
        details[str(d)]={'prior_rows':n,'rows':len(idx),'fraction':n/len(idx),'nonzero_adjustments':int((correction!=0).sum()),'rms_change':float(np.sqrt(np.mean(correction**2)))}
        print(d,details[str(d)],float((frame.past_pctr-frame.v15).mean()),flush=True)
        del b,h;gc.collect()
    all_rows=pd.concat(frames,ignore_index=True);bench.report(all_rows,['past_pctr'],OUT)
    r=json.loads((OUT/'past_pctr.json').read_text());passed=(all(r['days'][str(d)]['vs_v15']['mean']>0 for d in [2,3,4]) and r['fold_wins']>=3 and all(r[k]['weighted_vs_v15']['mean']>0 for k in ['all','late']))
    bench.write(OUT/'coverage.json',dict(by_day=details,eligible_for_export=passed,frozen_sha256=bench.digest(recipe),model_late_sha256=bench.digest(OUT/'model_d3.json')))


def export():
    rat=json.loads((OUT/'coverage.json').read_text())
    if not rat['eligible_for_export'] or rat['frozen_sha256']!=bench.digest(OUT/'choice.json'): raise ValueError('Export criterion failed')
    verify_clock(); model=fit(Source('train'),range(5));bench.write(OUT/'model_test.json',model)
    src=Source('test');b=Boundary('test',labels=False);s=b.predict(.25)[0].copy()
    for day in np.unique(src.days):
        idx,h,_=src.temporal(day);s[idx]+=correct(h,model)
    if not np.isfinite(s).all():raise ValueError('Nonfinite test scores')
    np.save(OUT/'scores_test.npy',s)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=['backtest','export']);{'backtest':experiment,'export':export}[cli.parse_args().stage]()
