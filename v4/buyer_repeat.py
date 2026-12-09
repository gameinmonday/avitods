"""Small shrinkage model for the chance of returning to a listing seen before this search."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from v3.common import Rows,d3_metric
from evaluate import group_starts,standardize_by_query
OUT=ROOT/'v4'/'repeat'
OUT.mkdir(exist_ok=True)
RIDGE=.07

def design(rows):
    a=rows.features('X',['user_item_views_7d','user_item_hours_since_view','abs_price_vs_user_logcat_median',
                 'price_pct','pctr_pct','user_logcat_view_share_7d'])
    views=np.nan_to_num(a[:,0]).clip(0,20)
    seen=(views>0).astype(float)
    hours=np.nan_to_num(a[:,1],nan=240).clip(0,400)
    budget=np.nan_to_num(a[:,2],nan=0).clip(0,4)
    text=rows.features('text',['txt_stem_query_coverage'])[:,0]
    return np.nan_to_num(np.c_[seen,np.log1p(views),seen*np.exp(-hours/4),seen*np.exp(-hours/48),
           seen*(budget-1),seen*(a[:,3]-.5),seen*(a[:,4]-.5),seen*(a[:,5]-.5),seen*(text-.5)])

def fit(X,base,m,qmask):
    active=np.maximum.reduceat(X[:,0],m.starts)>0
    qmask=qmask & active
    rows=np.repeat(qmask,m.sizes);x=X[rows];sizes=m.sizes[qmask];starts=np.r_[0,sizes.cumsum()[:-1]]
    y=m.y[rows]/np.repeat(m.ideal[qmask],sizes)
    mass=np.add.reduceat(y,starts)
    def loss(b):
        raw=base[rows]+x@b
        raw-=np.repeat(np.maximum.reduceat(raw,starts),sizes)
        ex=np.exp(raw);z=np.add.reduceat(ex,starts)
        grad=x.T@(ex*np.repeat(mass/z,sizes)-y)/len(starts)
        value=(mass@np.log(z)-y@raw)/len(starts)
        return value+.5*RIDGE*(b@b),grad+RIDGE*b
    opt=minimize(loss,np.zeros(X.shape[1]),method='L-BFGS-B',jac=True)
    if not opt.success:raise RuntimeError(opt.message)
    return opt.x, len(starts)

def main():
    rows=Rows('d3');m,ok,fold=d3_metric(rows);X=design(rows)
    qfold=np.full(len(ok),-1);qfold[ok]=fold
    src=ROOT/'v3'
    meta={}
    for k in list(range(5))+[None]:
        score=np.load(src/'selection/shortlist'/f'inc_fold{k}.npy') if k is not None else rows.read_path(str(src/'final_valid.npy'))
        score=.8*standardize_by_query(rows.group,score)
        b,n=fit(X,score,m,ok if k is None else ok&(qfold!=k))
        meta[str(k)]={'coef':b.tolist(),'active_searches':n}
        if k is not None:np.save(OUT/f'fold{k}.npy',score+X@b)
    (OUT/'params.json').write_text(json.dumps(meta,indent=2))
    for split in ('valid','early','test'):
        rows=Rows(split);base=rows.read_path(str(src/f'final_{split}.npy'))
        pred=.8*standardize_by_query(rows.group,base)+design(rows)@b
        np.save(OUT/f'pred_{split}.npy',pred)
    print('Fitted on',n,'eligible day-3 searches with revisits.',flush=True)
if __name__=='__main__': main()
