"""A partially pooled category model for each component's disagreement with the current V67."""
from scipy.optimize import minimize
from evaluate import PreparedNDCG,standardize_by_query
from v70.consensus import heads,signal,swap,experiment,write,ROOT,np,compare
from v8.data import COMPONENTS
from v71.jackknife import SPEC as chronology
OUT=ROOT/'results_v72/category'
EXPERTS=[*COMPONENTS,'micro','pctr']
SPEC={'primary':'pooled','motivation':'Absolute component quality differs by content and the V71 overall cost of dropping models did not transfer. Estimate only the part of model disagreement orthogonal to the V67 ordering scores. Use category-specific deviations with partial pooling.',
 'schedule':chronology['history'],'inputs':EXPERTS,'fit':'Normalized target/IDCG multinomial loss over active slates. Temperature 0.65 on frozen V67. Global ridge 800 and category ridge 160 on standardized expert residuals. Unrepresented categories retain only global corrections. D0–D1 keep V67.',
 'controls':'Category deviation alone and global effects alone. Score change limited to +/-0.14 after damping by .30.',
 'gate':'D2, D3 with >=3 positive folds, D4 and aggregate and weighted late and pooled positive vs V67.'}
def baseline(b,a,base,v):
    p=heads(b)
    z=v+signal(b,a)['affordable']
    change=swap(b,b.v12,[p.mean(0)],1)-base
    return z+change,p
def residuals(b,a,v,p):
    q=b.d.group
    micro=standardize_by_query(q,np.mean(p[:,:,1]+3*p[:,:,2],axis=0))
    pc=standardize_by_query(q,np.log(.001+a[:,0].astype(float)))
    x=np.column_stack([b.d.z,micro,pc])
    prior=standardize_by_query(q,v)
    coef=np.add.reduceat(x*prior[:,None],b.starts,axis=0)/b.sizes[:,None]
    x-=prior[:,None]*np.repeat(coef,b.sizes,axis=0)
    return np.clip(x,-2.5,2.5)
def sample(b,v,features,category):
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    good=(m.ideal>0)&(b.sizes>=2)
    mask=np.repeat(good,b.sizes)
    counts=b.sizes[good]
    y=b.d.y[mask]/np.repeat(m.ideal[good],counts)
    return features[mask],category[mask],v[mask],y,counts
def fit(src):
    x,c,v,y,n=[np.concatenate(a) for a in zip(*src)]
    order=np.argsort(c,kind='stable')
    cat,first=np.unique(c[order],return_index=True)
    starts=np.cumsum(n)-n
    total=np.add.reduceat(y,starts)
    lam=np.full((int(c.max())+2,len(EXPERTS)),160.)
    lam[0]=800.
    def loss(raw):
        beta=raw.reshape(lam.shape)
        slope=beta[1:]+beta[0]
        score=.65*v+np.einsum('ij,ij->i',x,slope[c])
        probs=np.exp(score)
        z=np.add.reduceat(probs,starts)
        residual=probs*np.repeat(total/z,n)-y
        cost=total@np.log(z)-score@y+.5*np.sum(lam*beta**2)
        derivative=lam*beta
        grad=np.add.reduceat((x*residual[:,None])[order],first,axis=0)
        derivative[0]+=grad.sum(0);derivative[cat+1]+=grad
        return cost,derivative.ravel()
    res=minimize(loss,np.zeros(lam.size),method='L-BFGS-B',jac=True,options={'ftol':1.e-10,'maxiter':50})
    if not res.success:raise ValueError(res.message)
    return res.x.reshape(lam.shape)
class Category:
    def __init__(self):self.history=[]
    def __call__(self,b,a,base,v):
        v,p=baseline(b,a,base,v)
        c=a[:,3].astype(int)
        assert np.min(c)>=0
        x=residuals(b,a,v,p)
        past=SPEC['schedule'][b.d.name]
        scores={'pooled':v,'local':v,'global_only':v}
        if past:
            beta=fit([self.history[i] for i in past])
            write(OUT/f'model_{b.d.name}.json',dict(names=EXPERTS,prior=beta[0].tolist(),offset=beta[1:].tolist()))
            generic=x@beta[0]
            local=np.einsum('ij,ij->i',x,beta[1:][np.minimum(c,len(beta)-2)])*(c<len(beta)-1)
            for name,shift in zip(scores,[generic+local,local,generic]):
                scores[name]=v+np.clip(.30*shift/.65,-.14,.14)
        self.history.append(sample(b,v,x,c))
        return scores|{'v67':v}
if __name__=='__main__':
    experiment('v72/category.py',SPEC,Category(),OUT)
    compare(OUT,['pooled','local','global_only'])
