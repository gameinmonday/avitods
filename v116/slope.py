"""Chronological regularized re-estimation of the continuous contributions measured in V114."""
from v114.ablate import ROOT,write,np,pd,run,against,decompose
from v23.contrast import pairs,SPEC as SCHEDULE
from scipy.optimize import minimize
OUT=ROOT/'results_v116/slope'
NAMES=['prior','pooled','dominant']
COLS=['phrase','repeated','batch','revisit','pairs','fresh','rewrite','related','catalog','rediscovery','budget','seconds']
SPEC=dict(primary='prior',anchor='V109 veto',schedule=SCHEDULE['schedule'],inputs=COLS,
   rule='Estimate regularized deviations from V109 on the continuous terms with the fixed V23 training pairs and mature chronological dates. Exclude the actual discrete exchange; keep V109 decisions fixed. Score corrections limited to 25 percent per contribution and 0.15 combined. Equal prior precision 16 on each coefficient in log odds. Controls share one coefficient, or only adjust repeat, pair and catalogue terms.',
   selection='V114 ablations were evaluated on reused dates. Require positive D2, D3 and >=3 D3 folds, D4, late, pooled and weighted late and pooled, then stress and gap.')
def fit(history,columns):
    z,y,w=[np.concatenate(parts) for parts in zip(*history)]
    x=np.column_stack((z[:,0],z[:,1:]@columns))
    center=np.zeros(x.shape[1]);center[0]=.65
    def cost(b):
        score=x@b
        reg=b-center
        loss=w@(np.logaddexp(0,score)-y*score)+8.*(reg@reg)
        grad=x.T@(w*(1./(1.+np.exp(-score))-y))+16.*reg
        return loss,grad
    res=minimize(cost,center,jac=True,method='L-BFGS-B',options={'ftol':1e-11})
    if not res.success:raise RuntimeError(res.message)
    coef=res.x
    return np.clip((columns@coef[1:])/max(coef[0],.5),-.25,.25),coef[0]
class Refit:
    def __init__(self):self.history=[]
    def __call__(self,b,a,base,v):
        anchors,parts=decompose(b,a,base,v)
        w=anchors['v109']
        x=np.column_stack([parts[k] for k in COLS])
        dates=SPEC['schedule'][b.d.name]
        out={};params={}
        identity=np.eye(len(COLS))
        for name,columns in zip(NAMES,[identity,np.ones((len(COLS),1)),identity[:,[COLS.index(k) for k in ['repeated','pairs','catalog']]]]):
            if dates:
                beta,scale=fit([self.history[j] for j in dates],columns)
                params[name]=dict(temperature=scale,offset=dict(zip(COLS,beta.tolist())))
                out[name]=w+np.clip(x@beta,-.15,.15)
            else:out[name]=w
        write(OUT/f'day{b.d.name}.json',dict(dates=dates,fits=params))
        self.history.append(pairs(b,w,x))
        return anchors|out
if __name__=='__main__':
    run('v116/slope.py',SPEC,Refit(),OUT,NAMES)
    against(OUT,NAMES)
