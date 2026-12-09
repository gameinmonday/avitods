"""Estimate nonlinear corrections to seven score scales on held-out day-3 queries."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtri
from common import V3,Rows,cache_file,current_d3,d3_metric,frozen,mixture,state,v2_columns
from evaluate import group_starts,standardize_by_query

OUT=V3/'rankshape'
PENALTY=.06

def shape_features(rows):
    names=list(frozen()['weights'])
    comp=v2_columns(rows,names)
    g=rows.group
    sizes=np.diff(np.r_[group_starts(g),len(g)])
    n=np.repeat(sizes,sizes)
    f=np.empty((len(g),4*len(names)),dtype=np.float32)
    for k,name in enumerate(names):
        z=comp[name]
        rank=pd.Series(z).groupby(g,sort=False).rank(method='average',ascending=False).to_numpy()
        normal=ndtri(1-(rank-.5)/n)
        f[:,4*k]=standardize_by_query(g,normal)-z
        for j,limit in enumerate((1,3,10),1):
            f[:,4*k+j]=rank<=limit
    return f

def fit(x,y,base,sizes,ideal):
    gains=y/np.repeat(ideal,sizes)
    starts=np.r_[0,sizes.cumsum()[:-1]]
    mass=np.add.reduceat(gains,starts)
    # The unmodified query score is the baseline. Coefficients start at exactly zero.
    def objective(b):
        raw=base + x@b
        raw-=np.repeat(np.maximum.reduceat(raw,starts),sizes)
        prob=np.exp(raw)
        norm=np.add.reduceat(prob,starts)
        loss=(mass@np.log(norm)-gains@raw)/len(sizes)
        grad=x.T@(prob*np.repeat(mass/norm,sizes)-gains)/len(sizes)
        return loss+.5*PENALTY*(b@b),grad+PENALTY*b
    sol=minimize(objective,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,
                 options=dict(maxiter=120,ftol=1e-12,gtol=1e-7))
    if not sol.success:raise RuntimeError(sol.message)
    return sol.x

def prefix():
    steps=state()['steps']
    before=next((i for i,x in enumerate(steps) if x['name']=='rankshape'),len(steps))
    return [x for x in steps[:before] if x['accepted']]

def incumbent(rows,steps):
    score=rows.read_path(str(V3/f'baseline_{rows.split}.npy'))
    for step in steps:
        score=mixture(rows.group,score,rows.read(step['candidate']),step['full_day3_share'])
    return score

def main():
    OUT.mkdir(exist_ok=True)
    rows=Rows('d3')
    met,eligible,fold=d3_metric(rows)
    qfold=np.full(len(met.ideal),-1)
    qfold[eligible]=fold
    x=shape_features(rows)
    steps=prefix()
    params={}
    for j in [0,1,2,3,4,None]:
        qsel=eligible if j is None else (eligible & (qfold!=j))
        rsel=np.repeat(qsel,met.sizes)
        base=standardize_by_query(rows.group,current_d3(rows,steps,j))
        b=fit(x[rsel].astype(np.float64),met.y[rsel],base[rsel],met.sizes[qsel],met.ideal[qsel])
        params[str(j)]=b.tolist()
        if j is not None:
            np.save(OUT/f'fold{j}.npy',base+x@b)
    (OUT/'params.json').write_text(json.dumps(params,indent=2))
    for split in ['valid','early','test']:
        r=Rows(split)
        score=standardize_by_query(r.group,incumbent(r,steps))
        score+=shape_features(r)@b
        np.save(OUT/f'pred_{split}.npy',score)
    print('Seven component score curves, 28 coefficients, penalty',PENALTY,'scored.',flush=True)
if __name__=='__main__':main()
