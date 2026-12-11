"""Fit domain-weighted conditional pairwise gain models on mature historical days."""
import numpy as np
import pandas as pd
from v23.contrast import make,pairs,fit,Boundary,PreparedNDCG,SPEC as BASE
from v19.bench import reference,frame,report,write,ROOT,digest,details
import json
OUT=ROOT/'results_v24/transport'
SPEC={'base':'V22 supply','schedule':BASE['schedule'],'primary':'tilted','control':'robust','anchor':'contrast',
      'adjustment':'Weight each training pair by normalized sqrt of clipped V11 OOF test/train density ratio. Secondary robust estimator suppresses features with divergent per-day signs. Historical predictions never use the scored day labels.',
      'damping':.30,'clip':.20,'evaluation':'Fixed design, no tuning. Independent comparison vs V22 and V23.'}

def row_weights(b,v,ref):
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=np.flatnonzero((m.ideal>0)&(b.sizes>1))
    top=np.lexsort((b.d.item,-v,b.d.group))
    a,c=np.triu_indices(16,1)
    query,pair=np.nonzero(c[None,:]<b.sizes[ok,None])
    pos=ok[query]
    i=top[b.starts[pos]+a[pair]]; j=top[b.starts[pos]+c[pair]]
    qs=pos[b.d.y[i]!=b.d.y[j]]
    ratio=ref.set_index('query_index').loc[m.group_ids[qs]].pooled_odds.to_numpy()
    return np.sqrt(np.clip(ratio,.2,5.))

def estimated(history):
    single=np.stack([fit([d]) for d in history])
    b=fit(history)
    # Continuous agreement-weighted attenuation of the residual coefficients.
    agree=abs(single.mean(0))/(np.abs(single).mean(0)+1e-8)
    robust=b.copy()
    robust[1:]*=.83*agree[1:]
    return {'tilted':b,'robust':robust}

def pred(v,x,coef):
    return v+np.clip(SPEC['damping']*(x@coef[1:])/max(coef[0],.5),-SPEC['clip'],SPEC['clip'])

def main():
    write(OUT/'choice.json',{**SPEC,'sha256':digest(ROOT/'v24/transport.py')})
    ref=reference();history=[];results=[]
    for day in range(5):
        allowed=SPEC['schedule'][str(day)]
        b=Boundary(day,labels=True)
        v,x,cols=make(b)
        if allowed:
            betas=estimated([history[i] for i in allowed])
            write(OUT/f'day{day}.json',{k:dict(zip(['gap',*cols],beta.tolist())) for k,beta in betas.items()})
            scores={k:pred(v,x,beta) for k,beta in betas.items()}
        else:scores={'tilted':v,'robust':v}
        z,t,w=pairs(b,v,x)
        ratio=row_weights(b,v,ref)
        history.append((z,t,w*ratio/np.average(ratio,weights=w)))
        row=frame(b,dict(v22=v,**scores),ref)
        results.append(row)
        print(day,[(k,round(float((row[k]-row.v22).mean())*1e6)) for k in scores],flush=True)
        del x,b
    f=pd.concat(results,ignore_index=True)
    report(f,scores.keys(),OUT)
    stats={}
    for col in scores:
        now=f.drop(columns='v15').rename(columns={'v22':'v15',col:'candidate'})
        stats[col]=details(now)
        s=stats[col]
        print(col,s['all']['vs_v15'],s['late']['weighted_vs_v15'],s['fold_wins'])
    write(OUT/'against_v22.json',json.loads(json.dumps(stats).replace('v15','v22')))
if __name__=='__main__':main()
