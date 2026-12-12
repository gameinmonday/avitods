"""Estimate P(contact went to j rather than i | they got one contact and one open)."""
from scipy.optimize import minimize
from scipy.special import expit
from v186.context import current,against,trial,ROOT,np,pd,write,digest,dataset,heads
from v191.value import DAYS
from v192.pairs import OUT,values,history,LABELS
NAMES=['pair_choice','cutoff','open_guard']
USE=[LABELS.index(k) for k in ['prior','priority','pctr','logprice','pricerank','promo','premium','round','common','budget','close','free','young','age','agepos','return','count','recent','focus','cat','agecat','first','complete','trigram','digit','caps','title','flat','samebrand']]
SPEC=dict(primary=NAMES[0],anchor='V183 expensive',schedule={str(k):list(v) for k,v in DAYS.items()},test_days=[0,1,2,3,4],
    sources={p:digest(ROOT/p) for p in ['v192/pairs.py','v191/value.py','v186/context.py','v70/consensus.py']},
    motivation='Compare listings with contact against listings with action but no contact in the same query. There are 1911 pairs in 562 slates on D0–2. The chance of contact was higher for recently viewed items and lower for prices exceeding the log median by .65, on all three dates. Query-specific differences in the probability of any contact cancel in pairwise contrasts.',
    model='Ridge logistic conditional comparison on oriented contacted-minus-opened vectors. Every such pair is weighted by 2/IDCG divided by the number of pairs in this slate, then rescaled to one effective point per contributing slate on average. No intercept. Conditional V6 log odds coefficient shrunk towards 1. Ridge 12 elsewhere. Only earlier dates for each target, D0 unchanged.',
    features=[LABELS[i] for i in USE],
    scoring='Inspect adjacent pairs inside top 11. Gap in V183 <=.08. If contact-choice log odds of the lower listing minus one posterior SD exceeds log(1.25) and mean V6 P(action) ratio is at least .95, exchange one pair with greatest positive posterior margin times action probability times discount gap. Controls only the cutoff or require no action probability loss.',
    gate='Positive D0-2, D3 (at least three of five parts), D4, late, all, weighted late and all. Inspect direct contact gain and D0→4 before any adoption. Exploratory dates.')
def inputs(b,gap=False):
    if gap:
        assert b.d.name=='4'
        p=np.stack([np.load(f'/tmp/gap98/gap_networks/{i}.npy') for i in [20262,67031,67049]]).mean(0)
    else:p=heads(b).mean(0)
    assert p.shape==(len(b.d.rows),3)
    np.testing.assert_allclose(p.sum(1),1.,atol=2e-6,rtol=0.)
    return np.log(p[:,2].astype(float).clip(min=1e-10))-np.log(p[:,1].astype(float).clip(min=1e-10)),p[:,1:].astype(float).sum(1)
def fit(records):
    x,g,w=map(np.concatenate,zip(*records))
    n=sum(len(np.unique(t[1])) for t in records)
    w=w*(n/w.sum());x=x[:,USE]
    prior=np.zeros(x.shape[1]);prior[0]=1.
    def loss(v):
        z=x@v
        return w@np.logaddexp(0.,-z)+6*(v-prior)@(v-prior),-x.T@(w*expit(-z))+12*(v-prior)
    r=minimize(loss,prior,jac=True,method='L-BFGS-B',options=dict(ftol=1.e-12,maxiter=300))
    if not r.success:raise ValueError(r.message)
    p=expit(x@r.x)
    cov=np.linalg.inv(x.T@(x*(w*p*(1-p))[:,None])+12*np.eye(len(prior)))
    return dict(n=n,pairs=len(w),coef=r.x.tolist(),cov=cov.tolist())
def adjustments(b,a,base,inp,model):
    if model is None:return {k:np.zeros_like(base) for k in NAMES}
    offset,act=inp
    order=np.lexsort((b.d.item,-base,b.d.group))
    position=np.arange(len(order))-np.repeat(b.starts,b.sizes)
    tied=(base[order[1:]]==base[order[:-1]])&(position[1:]>0)
    any_tie=np.r_[False,tied]|np.r_[tied,False]
    k=np.flatnonzero((position[1:]>0)&(position[1:]<=10)&~any_tie[1:]&~any_tie[:-1])
    left=order[k];right=order[k+1]
    near=(base[left]-base[right]<=.08)&(act[right]>=.95*act[left])
    left=left[near];right=right[near];rank=position[k[near]+1]
    d=(values(b,a,right,base,offset)-values(b,a,left,base,offset))[:,USE]
    mean=d@np.asarray(model['coef'])
    sd=np.sqrt(np.sum((d@np.asarray(model['cov']))*d,axis=1).clip(min=0))
    margin=mean-sd
    accept=margin>=np.log(1.25)
    disc=1/np.log2(rank+1)-np.where(rank<10,1/np.log2(rank+2),0.)
    importance=disc*np.minimum(act[left],act[right])*margin
    def select(mask):
        i=np.flatnonzero(mask)
        group=b.d.group[left[i]]
        order=np.lexsort((left[i],-importance[i],group))
        keep=i[order[np.unique(group[order],return_index=True)[1]]]
        out=np.zeros_like(base)
        gap=base[left[keep]]-base[right[keep]]
        out[left[keep]]=-gap;out[right[keep]]=gap
        return out
    return dict(pair_choice=select(accept),cutoff=select(accept&(rank==10)),open_guard=select(accept&(act[right]>=act[left])))
class Backtest:
    def __init__(self):self.records={};self.model={}
    def __call__(self,b,a,z):
        day=int(b.d.name);base=current(b,a,z)[0]
        inp=inputs(b)
        prev=DAYS[day]
        if prev not in self.model:self.model[prev]=fit([self.records[d] for d in prev]) if prev else None
        model=self.model[prev]
        effect=adjustments(b,a,base,inp,model)
        coverage={k:int(np.logical_or.reduceat(v!=0,b.starts).sum()) for k,v in effect.items()}
        write(OUT/f'coverage_{day}.json',dict(coverage=coverage,train_days=list(prev),observations=model and model['n'],events=model and model['pairs'],parameters=model and dict(zip(SPEC['features'],model['coef']))))
        if day<3:self.records[day]=history(b,a,base,inp[0])
        return {k:base+d for k,d in effect.items()}
def gap():
    from v191.gap import replay,report
    b,a,z=dataset(0)
    model=fit([history(b,a,current(b,a,z)[0],inputs(b)[0])])
    b,a,prior=replay()
    report(b,prior,adjustments(b,a,prior,inputs(b,True),model),ROOT/'results_v192/gap')
if __name__=='__main__':
    trial('v192/choice.py',SPEC,OUT,Backtest(),NAMES)
    against(OUT,NAMES)
    gap()
