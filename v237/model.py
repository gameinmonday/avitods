"""Posterior expected pairwise utility with separate IDCG denominators."""
from v237.diagnose import ROOT,OUT,np,pd,expit,forecasts,pair_targets,graph,edges
from v237 import posterior as post
from scipy.optimize import brentq
DAYS={d:tuple(range(min(3,d))) for d in range(5)}
def key(b,p,i,r):
    pressure=np.searchsorted([.3,.55,.9,1.4],post.exposure(b,p)[i])
    tier=np.searchsorted([1,3,7],r)
    return 5*tier+pressure
def history(day):
    from v233.base import current,dataset
    b,a,z=dataset(day)
    return record(b,a,current(b,a,z),forecasts(b))
def record(b,a,s,heads):
    prob=heads.mean(0,dtype=np.float64)
    index=np.flatnonzero(b.d.y>0)
    _,rank=graph(b,s)
    X=post.cells(b,a,s,rank,prob,index)
    mark=(b.d.y[index]==3).astype(float)
    logit=post.odds(prob[index])
    t=pair_targets(b,s)
    i,j,r=t['i'],t['j'],t['rank']
    context=key(b,prob,i,r)
    active=t['selected']|t['both']
    pair=np.stack([context,s[i]-s[j],t['lower'],t['d1'],t['e'],t['b']],axis=1)
    return dict(x=X,mark=mark,logit=logit,pair=pair[active],queries=len(b.starts))
def fit(hist):
    cat=lambda k:np.concatenate([r[k] for r in hist])
    posterior=post.fit(cat('x'),cat('mark'),cat('logit'))
    context,step,selected,t,extra,both=cat('pair').T
    # Conditional action choice with exactly one positive in the pair.
    # Mild slope shrinkage to the D0–2 diagnostic estimate of about 0.5.
    def gradient(beta):
        return float((step*t)@(selected-expit(-beta*step))+25*(beta-.5))
    beta=brentq(gradient,.01,4.) if gradient(.01)<0<gradient(4.) else .5
    k=context.astype(int)
    # Smooth joint-action and contact increments toward the pooled ratio.
    def sums(u):return np.bincount(k,weights=u,minlength=20)
    def ratio(u):return (sums(u)+120.*u.sum()/t.sum())/(sums(t)+120.)
    P=ratio(extra);Q=ratio(both)
    assert np.all((0<P)&(P<2)) and np.all(Q>=0.)
    return dict(posterior=posterior,beta=beta,P=P,Q=Q,norm=np.clip(sums(t)/max(1.,t.sum()),.002,.25))
def report(model):
    post=model['posterior']
    return dict(beta=model['beta'],P=model['P'].tolist(),Q=model['Q'].tolist(),n=post['n'],events=post['contacts'],
                calibration=post['t'].tolist(),retained=len(post['models']),groups=post['summary'])

def forecasts_for_pairs(b,a,s,heads,model):
    p=heads.mean(0,dtype=np.float64)
    i,j,r=edges(b,s)
    keep=(s[i]-s[j]<=.12)
    i=i[keep];j=j[keep];r=r[keep]
    _,rank=graph(b,s)
    present,inv=np.unique(np.r_[i,j],return_inverse=True)
    l,h=np.split(inv,2)
    x=post.cells(b,a,s,rank,p,present)
    logit=post.odds(p[present])
    m,var,cov=post.moments(x,logit,model['posterior'],l,h)
    cell=key(b,p,i,r)
    P=model['P'][cell];Q=model['Q'][cell]
    w=expit(model['beta']*(s[j]-s[i]))
    lower=P*w+Q;upper=P*(1.-w)+Q
    benefit=lower*m[h]-upper*m[l]
    variance=lower**2*var[h]+upper**2*var[l]-2*lower*upper*cov
    assert np.all(variance>=-1.e-12)
    mean=(2*w-1)+benefit
    cond=heads[:,:,2]/heads[:,:,1:].sum(2).clip(min=1.e-10)
    uncertainty=(cond[:,j]*lower-cond[:,i]*upper).std(0)
    sd=np.sqrt(variance.clip(min=0)+uncertainty**2)
    prior=expit(logit)
    residual=mean-(lower*prior[h]-upper*prior[l])
    scale=1./np.log2(1+r)-np.where(r<10,1./np.log2(2+r),0.)
    act=p[:,1]+p[:,2]
    mass=(act[i]+act[j]-2*act[i]*act[j])*scale
    return dict(i=i,j=j,r=r,mean=mean,sd=sd,residual=residual,mass=mass,predict_gain=benefit,
           raw_contact=p[j,2]-p[i,2],raw_action=act[j]-act[i],gain_contact=m[h]-m[l],
           contact_votes=(heads[:,j,2]>heads[:,i,2]).sum(0),action_votes=(heads[:,j,0]<heads[:,i,0]).sum(0))

def variants(t):
    m=t['mean'];d=t['sd'];a=t['raw_action']>=0.
    c=(t['contact_votes']>=2)
    return dict(mean=m,credible=m-.5*d,strict=m-d,residual=t['residual']-.5*d,
            compatible=np.where(a,m-.5*d,-np.inf),paired=np.where(a&c,m-.5*d,-np.inf))
def pair_swaps(b,s,t,merit,first,last):
    # Weighted matching on a path of up to ten edges. A card takes part in at
    # most one swap. The top and cutoff can be independently protected.
    valid=(merit>0)&(t['r']>=first)&(t['r']<=last)
    i=t['i'][valid];j=t['j'][valid]
    q=np.searchsorted(b.starts,i,side='right')-1
    r=t['r'][valid]
    value=np.zeros((len(b.starts),11),float)
    value[q,r]=merit[valid]*t['mass'][valid]
    total=value.copy()
    for k in range(2,last+1):
        total[:,k]=np.maximum(total[:,k-1],total[:,k-2]+value[:,k])
    chosen=np.zeros_like(total,bool)
    skip=np.zeros(len(b.starts),bool)
    for k in range(last,0,-1):
        take=~skip&(total[:,k]>total[:,k-1])
        chosen[:,k]=take
        skip=take
    keep=chosen[q,r];i=i[keep];j=j[keep]
    assert len(np.unique(np.r_[i,j]))==2*len(i)
    out=s.copy()
    out[i]=s[j];out[j]=s[i]
    return out,dict(exchanges=len(i),queries=int(chosen.any(1).sum()),positions=np.bincount(r[keep],minlength=11).tolist())
