"""Chronological conditional logit of gain near the top and the cutoff. Compare only local CHOICES."""
from v19.bench import reference,frame,report,write,ROOT,array,digest
from v22.auction import variants as auction
from v15.metric_boundary import Boundary
from evaluate import PreparedNDCG
import numpy as np
from scipy.optimize import minimize
import pandas as pd
OUT=ROOT/'results_v23/contrast'
SPEC={'base':'V22 supply','window':16,'temperature_prior':.75,'shrink':.30,'lambda':120,
      'likelihood':'Bradley-Terry with weight abs(target delta)/IDCG times local score kernel. Only V22 positions 1-16. Counterfactual pair sampling is exhaustive.',
      'schedule':{'0':[],'1':[],'2':[0],'3':[0,1],'4':[0,1,2],'test':[0,1,2,3,4]},
      'decision':'One predeclared model, no checkpoint or residual strength tuning. Retain only if beats V22 on D2, D3 (at least three folds), D4, shifted late and unweighted.'}

def make(b):
    a=array(b)
    sh=array(b,'offer_shape','v2/cache')
    h=array(b,'history_context','v2/cache')
    t=array(b,'text')
    c=array(b,'context')
    r=array(b,'relative')
    def repeat(v):return np.repeat(v,b.sizes)
    def maxflag(v):return (v==repeat(np.maximum.reduceat(v,b.starts))).astype(float)
    logt=np.log1p(a[:,2].astype(float))
    price=abs(a[:,14])
    delta=a[:,1].astype(float)
    cheapest=maxflag(-delta)
    hours=np.exp(-np.nan_to_num(a[:,12],nan=1000)/48)
    seen=a[:,8]>0
    reach=np.log1p(a[:,9]).clip(0,4)/4
    v=auction(b,b.predict(.25)[0])['supply']
    cols=dict(peer_duplicated=sh[:,13],exact_bucket=sh[:,0]<.15,dense=sh[:,2]/2,
        group_burst=(sh[:,0]<1)*(sh[:,2]>1),round=sh[:,4].clip(0,4)/2,very_round=sh[:,9]<1e-4,
        user_price=np.exp(-price),user_views=reach*np.exp(-price),user_recent=hours*np.exp(-price),same_price=price==0,
        out_of_range=np.tanh(a[:,14]/2),seen=seen,revisit=seen*(a[:,8]>=2),user_price_rank=h[:,14],
        top_price=maxflag(delta),cheapest=cheapest,price_rank=a[:,23],price_z=a[:,24].clip(-2,2)/2,
        alone_price=sh[:,10].clip(0,1),same_title=h[:,0],substitutes=h[:,1].clip(0,3)/2,
        common_term=c[:,0],close_title=c[:,7],title_len=t[:,1].clip(0,70)/45,
        title_precision=t[:,10],literal=t[:,8],max_rel=maxflag(r[:,0]),max_tri=maxflag(r[:,2]),
        age=logt/4,age_rank=a[:,28],newest=maxflag(-logt),new_recent=(logt<2.8)*hours,
        popularity=a[:,16],top_pctr=maxflag(a[:,0]),readership=h[:,13],low_price=(a[:,1]<=10))
    return v,np.nan_to_num(np.column_stack(list(cols.values())),nan=0.,posinf=0.,neginf=0.).clip(-3,3),list(cols)

def pairs(b,v,x):
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=np.flatnonzero((m.ideal>0)&(b.sizes>1))
    top=np.lexsort((b.d.item,-v,b.d.group))
    a,c=np.triu_indices(16,1)
    query,pair=np.nonzero(c[None,:]<b.sizes[ok,None])
    pos=ok[query]
    i=top[b.starts[pos]+a[pair]]; j=top[b.starts[pos]+c[pair]]
    delta=b.d.y[i].astype(float)-b.d.y[j]
    nonzero=delta!=0
    i,j,y,qs=i[nonzero],j[nonzero],delta[nonzero],pos[nonzero]
    gap=v[i]-v[j]
    weight=abs(y)/m.ideal[qs]*np.exp(-gap/.65)
    return np.column_stack((gap,x[i]-x[j])),y>0,weight

def fit(history):
    z,y,w=[np.concatenate(values) for values in zip(*history)]
    prior=np.zeros(z.shape[1]);prior[0]=SPEC['temperature_prior']
    penalty=np.full_like(prior,SPEC['lambda']);penalty[0]=10.
    def loss(b):
        margin=z@b
        reg=penalty*(b-prior)
        obj=w@(np.logaddexp(margin,0)-margin*y)+.5*reg@(b-prior)
        grad=z.T@(w*(1/(1+np.exp(-margin))-y))+reg
        return obj,grad
    opt=minimize(loss,prior,jac=True,method='L-BFGS-B')
    if not opt.success:raise RuntimeError(opt.message)
    return opt.x

def main():
    write(OUT/'choice.json',{**SPEC,'sha256':digest(ROOT/'v23/contrast.py')})
    ref=reference();history=[];results=[]
    for day in range(5):
        allowed=SPEC['schedule'][str(day)]
        b=Boundary(day,labels=True)
        v,x,cols=make(b)
        if allowed:
            coef=fit([history[i] for i in allowed])
            write(OUT/f'day{day}.json',dict(zip(['gap',*cols],coef.tolist())))
            add=SPEC['shrink']*x@coef[1:]/max(float(coef[0]),.5)
            scores=v+np.clip(add,-.2,.2)
        else:scores=v
        history.append(pairs(b,v,x))
        row=frame(b,dict(v22=v,contrast=scores),ref)
        results.append(row)
        print(day,round(float((row.contrast-row.v22).mean())*1e6),flush=True)
        del x,b
    f=pd.concat(results,ignore_index=True)
    report(f,['contrast'],OUT)
    from v19.bench import details
    now=f.drop(columns='v15').rename(columns={'v22':'v15','contrast':'candidate'})
    stats=details(now)
    import json
    write(OUT/'against_v22.json',json.loads(json.dumps(stats).replace('v15','v22')))
    print(stats['all']['vs_v15'],stats['late']['weighted_vs_v15'])
if __name__=='__main__':main()
