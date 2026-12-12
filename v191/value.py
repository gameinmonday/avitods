"""Estimate excess normalized gain of a contact rather than its raw gain."""
import json
from scipy.special import expit
from scipy.optimize import minimize
from v186.context import ROOT,PreparedNDCG,dataset,heads,current,trial,against,np,pd,write,digest,original,ci
from v191.diagnose import counterfactual
OUT=ROOT/'results_v191/value'
NAMES=['excess','signed','credible']
DAYS={d:tuple(range(min(3,d))) for d in range(5)}
SPEC=dict(primary=NAMES[0],anchor='V183 expensive',schedule={str(k):list(v) for k,v in DAYS.items()},test_days=[0,1,2,3,4],
    sources={p:digest(ROOT/p) for p in ['v191/diagnose.py','v186/context.py','v70/consensus.py']},
    motivation='If the listing is the sole action its normalized gain equals 1 for either action. Compute the counterfactual gain increment when a click changes to a contact and ideal DCG changes with it. D0–2 diagnostic: the 977 contacts had direct gain 726.67 and incremental gain 177.01. A V6 mean conditional contact forecast allocated 166.02 to that increment.',
    model='Among engaged rows only, f=1/IDCG(y=1), h=3/IDCG(y=3), e=h-f. Fit two logistic regressions. Exposure head estimates E[e]/(2 E[f]) as e/(2f) with weight f. Contact head estimates E[e 1(contact)]/E[e] as the contact label with weight e and mean V6 contact-vs-open log odds offset. Category intercepts and price slopes use independent ridge penalties. Training uses rows from earlier days only.',
    scoring='Product of the two heads times two gives conditional extra normalized gain relative to E[f]. Take log1p and subtract the same expression under the original contact forecast. Apply positive residuals only (cap .06). Signed control also applies negative residuals. Credible control requires posterior odds improve by at least 0.75 ridge standard errors over V6 and applies only positive differences. Same first 16 incumbent rows in each query. D0 unchanged.',
    gate='Positive D0-2, D3 (at least three of five parts), D4, late, all, weighted late and all. Inspect direct contact gain and D0→4 before any adoption. Exploratory dates.')
def odds(b,gap=False):
    if gap:
        assert b.d.name=='4'
        p=np.stack([np.load(f'/tmp/gap98/gap_networks/{i}.npy') for i in [20262,67031,67049]]).mean(0)
    else:p=heads(b).mean(0)
    assert p.shape==(len(b.d.rows),3)
    np.testing.assert_allclose(p.sum(1),1.,atol=2e-6,rtol=0.)
    return np.log(p[:,2].astype(float).clip(min=1e-10))-np.log(p[:,1].astype(float).clip(min=1e-10))
def material(b,a,k,offset):
    x=a[k].astype(float)
    one=np.ones(len(x))
    available=(x[:,8]>0)
    c=np.add.reduceat((a[:,8]>0).astype(int),b.starts)
    n=np.repeat(c,b.sizes)[k]
    logp=np.log1p(x[:,1]);logp_diff=(logp-x[:,26]).clip(-3,3)
    viewed=np.log1p(x[:,8])
    budget=np.nan_to_num(x[:,14]).clip(-3,3)
    p=(x[:,23]-.5)*2.
    lag=np.nan_to_num(x[:,10],nan=1.e6)
    cols=np.column_stack([one, (x[:,5]==0),(x[:,7]==0),np.log1p(x[:,7])/3.,np.log1p(x[:,9])/3.,np.nan_to_num(x[:,11]),
        np.log(x[:,15]/35.), x[:,19]*4.,x[:,20]*12., (x[:,0]-x[:,19])/.10, x[:,16]-.5,x[:,22]-.5,
        (x[:,1]==0), (logp-8.)/3., p,.5*logp_diff, abs(p), np.sqrt(x[:,41]), budget*.5,abs(budget)*.5,
        np.isfinite(x[:,14])&(abs(budget)<.15), available,viewed, available*(n==1),np.log1p(n), np.exp(-lag/48.),
        (np.log1p(x[:,2])-4.)/2., x[:,28]-.5, (x[:,2]<2),offset[k]+3.7])
    cols=np.nan_to_num(cols).clip(-4,4)
    cat=x[:,3].astype(int)
    return (cols,cat,p,offset[k])
def design(obs,classes):
    x,c,p,offset=obs
    u=(c[:,None]==classes[None,:]).astype(float)
    return np.column_stack([x,u,u*p[:,None]]),offset
def events(b,a,offset):
    idx=np.flatnonzero(b.d.y>0)
    f,h=counterfactual(b,idx)
    e=h-f
    assert np.min(e)>=-1e-14 and np.all(e<2*f)
    y=(b.d.y[idx]==3).astype(float)
    return (*material(b,a,idx,offset),f,e,y)
def fit_head(x,obj,w,offset,reg):
    w=w/w.mean()
    def loss(v):
        z=x@v+offset
        p=expit(z)
        return w@(np.logaddexp(0.,z)-obj*z)+.5*reg@(v*v), x.T@(w*(p-obj))+reg*v
    r=minimize(loss,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,options=dict(ftol=1.e-12,maxiter=300))
    if not r.success:raise ValueError(r.message)
    p=expit(x@r.x+offset)
    inv=np.linalg.inv(x.T@(x*(w*p*(1-p))[:,None])+np.diag(reg))
    return r.x,inv
def fit(records):
    x,cat,p,off,f,e,y=map(np.concatenate,zip(*records))
    classes=np.unique(cat)
    mat,_=design((x,cat,p,off),classes)
    reg=np.r_[.15,np.full(x.shape[1]-1,18.),np.full(len(classes),8.),np.full(len(classes),30.)]
    exposure,_=fit_head(mat,e/(2*f),f,0.,reg*3.)
    contact,cov=fit_head(mat,y,e,off,reg)
    return dict(classes=classes.tolist(),exposure=exposure.tolist(),contact=contact.tolist(),cov=cov.tolist(),n=int(len(y)),events=int(y.sum()),effective=int((e>0).sum()))
def score_adjustments(b,a,base,offset,model):
    zeros=np.zeros_like(base)
    if not model:return {k:zeros for k in NAMES}
    order=np.lexsort((b.d.item,-base,b.d.group));idx=order[np.arange(len(order))-np.repeat(b.starts,b.sizes)<16]
    obs=material(b,a,idx,offset)
    mat,off=design(obs,np.asarray(model['classes']))
    e=2.*expit(mat@np.asarray(model['exposure']))
    r=mat@np.asarray(model['contact'])
    sd=np.sqrt(np.sum((mat@np.asarray(model['cov']))*mat,axis=1).clip(min=0))
    d=np.log1p(e*expit(off+r))-np.log1p(e*expit(off))
    def pad(z):
        out=zeros.copy()
        out[idx]=z.clip(-.06,.06)
        return out
    return dict(excess=pad(np.maximum(0,d)),signed=pad(d),credible=pad(d*(r>=.75*sd)))
def history(day):
    b,a,z=dataset(day)
    return events(b,a,odds(b))
class Backtest:
    def __init__(self):self.records={};self.model={}
    def __call__(self,b,a,z):
        day=int(b.d.name);base=current(b,a,z)[0]
        offset=odds(b)
        prev=DAYS[day]
        if prev not in self.model:self.model[prev]=fit([self.records[d] for d in prev]) if prev else None
        model=self.model[prev]
        effect=score_adjustments(b,a,base,offset,model)
        coverage={k:dict(rows=int(np.count_nonzero(v)),slates=int(np.logical_or.reduceat(v!=0,b.starts).sum()),avg=float(v.mean()),std=float(v.std()),q99=float(np.quantile(abs(v),.99))) for k,v in effect.items()}
        write(OUT/f'coverage_{day}.json',dict(coverage=coverage,train_days=list(prev),observations=model and model['n'],events=model and model['events'],with_competitors=model and model['effective'],classes=model and len(model['classes']),width=model and len(model['contact'])))
        if day<3:self.records[day]=events(b,a,offset)
        return {k:base+d for k,d in effect.items()}
if __name__=='__main__':
    trial('v191/value.py',SPEC,OUT,Backtest(),NAMES)
    against(OUT,NAMES)
