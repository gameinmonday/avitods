"""Finite Bayesian mixtures for rare contact marks and joint predictive moments."""
import numpy as np
from scipy.special import expit,logsumexp
from scipy.optimize import minimize
THETA=np.linspace(-2.7,2.7,19)
SD=(.20,.45,.80)
NAMES=['global','category','market','age','budget','history','return','price_age','budget_return',
       'history_price','category_price','category_age','category_history','query_pressure','odds_price',
       'odds_return','recency_price','rank_pressure','rank_price','rank_disagreement','calendar']
def odds(p):
    return np.log(p[:,2].astype(float).clip(min=1.e-10))-np.log(p[:,1].astype(float).clip(min=1.e-10))
def exposure(b,p):
    return np.repeat(np.add.reduceat(p[:,1]+p[:,2],b.starts),b.sizes)
def cells(b,a,s,rank,p,index):
    # All partitions have fixed boundaries in original units. The encoding of
    # a row does not depend on the presence of that cell in the training data.
    def cut(t,edges):return np.searchsorted(edges,t,side='right')
    x=a[index]
    n=x[:,9];views=x[:,8]
    cat=x[:,3].astype(int)
    amount=cut(x[:,23],[.1,.3,.5,.7,.9])
    age=cut(x[:,2],[3,15,60,180,720])
    history=cut(n,[1,5,20,60])
    phase=np.where(views==0,0,np.where(x[:,10]<24,1,2)+2*(views>=2))
    lag=np.where(np.isfinite(x[:,12]),cut(x[:,12],[6,24,72]),4)
    budget=np.where(np.isfinite(x[:,14]),cut(x[:,14],[-1.,-.3,0.,.3,1.]),6)
    action=np.asarray(p[:,1]+p[:,2],float)
    anchor=rank[index]
    pos=cut(anchor,[1,3,7,10,20])
    pressure=cut(exposure(b,p)[index],[.25,.5,.8,1.2,2.])
    cond=cut(odds(p[index]),[-4.15,-3.95,-3.75,-3.55,-3.35])
    qprice=cut(x[:,1],[500,2000,10000,50000])
    # Disagreement with the V6 model at equal V225 rank bands.
    gap=(np.log(action[index].clip(min=1.e-9))-np.log(np.repeat(np.add.reduceat(action,b.starts)/b.sizes,b.sizes)[index].clip(min=1.e-9)))
    relative=np.maximum.reduceat(s,b.starts)
    deviation=gap+.50*(np.repeat(relative,b.sizes)[index]-s[index])
    disagreement=cut(deviation,[-.3,0.,.35,.8,1.3])
    calendar=(age*2+(x[:,2]*24<np.nan_to_num(x[:,12])))*5+lag
    vals=np.stack([cat*0,cat,amount,age,budget,history,phase,amount*6+age,budget*5+phase,
          history*6+amount,cat*6+amount,cat*6+age,cat*5+history,pressure*5+history,cond*6+amount,
          cond*5+phase,lag*6+amount,pos*6+pressure,pos*5+qprice,pos*6+disagreement,calendar],axis=1)
    assert np.isfinite(vals).all() and vals.shape==(len(index),len(NAMES))
    return vals.astype(np.int32)
def linear(logit,y):
    # Gaussian prior pulls slope to 1, baseline log odds to the previous model.
    X=np.column_stack([np.ones(len(y)),logit+3.7])
    penalty=np.array([9.,4.])
    def objective(t):
        z=logit+X@t
        return float(np.logaddexp(0.,z).sum()-y@z+.5*penalty@(t*t)),X.T@(expit(z)-y)+penalty*t
    opt=minimize(objective,np.zeros(2),method='L-BFGS-B',jac=True,bounds=[(-2,2),(-.95,3.)])
    assert opt.success and np.isfinite(opt.x).all()
    return opt.x
def apply(logit,t):return logit+t[0]+t[1]*(logit+3.7)

def fit(x,y,logit):
    y=np.asarray(y,float)
    t=linear(logit,y)
    z=apply(logit,t)
    # Integrate bounded log-odds residuals under three prior scales. For rare
    # baseline probabilities, the shift -sigma^2/2 approximately preserves
    # expected risk in a completely unseen cell.
    loglike=y[:,None]*THETA-(np.logaddexp(0.,z[:,None]+THETA)-np.logaddexp(0.,z)[:,None])
    models=[]
    for j,key in enumerate(NAMES):
        group,ids=np.unique(x[:,j],return_inverse=True)
        sums=np.zeros((len(group),len(THETA)))
        np.add.at(sums,ids,loglike)
        for sd in SD:
            prior=-.5*np.square((THETA+.5*sd*sd)/sd)
            prior=prior-logsumexp(prior)
            ll=sums+prior
            m=logsumexp(ll,axis=1)
            posterior=np.vstack([np.exp(ll-m[:,None]),np.exp(prior)])
            models.append(dict(key=key,index=j,sd=sd,log_evidence=float(m.sum()),ids=group,prob=posterior))
    # Temper the partition evidence because several marks can share a query.
    lw=.5*np.array([r['log_evidence'] for r in models])
    weights=np.exp(lw-logsumexp(lw))
    # Keep almost all posterior mass while avoiding long tails at inference.
    order=np.argsort(-weights,kind='stable')
    selected=order[:np.searchsorted(np.cumsum(weights[order]),.999)+1]
    result=[dict(models[k],weight=float(weights[k]/weights[selected].sum())) for k in selected]
    summary=[{k:m[k] for k in ['key','sd','log_evidence','weight']} for m in result]
    return dict(models=result,t=t,n=len(y),contacts=int(y.sum()),summary=summary)

def moments(x,logit,fit,left=None,right=None):
    """E[c_i], E[c_i²], E[c_i c_j]. Equal cells share the *same* latent draw."""
    q=expit(apply(logit,fit['t'])[:,None]+THETA)
    mean=np.zeros(len(q));second=np.zeros(len(q))
    both=None if left is None else np.zeros(len(left))
    for model in fit['models']:
        v=x[:,model['index']];known=model['ids']
        ix=np.searchsorted(known,v).clip(max=len(known)-1)
        ix[known[ix]!=v]=len(known)
        np.testing.assert_array_equal(ix<len(known),np.isin(v,known))
        weight=model['weight']
        m=model['prob'][ix]
        partial=np.einsum('ij,ij->i',q,m)
        mean+=weight*partial
        second+=weight*np.einsum('ij,ij,ij->i',q,q,m)
        if both is not None:
            use=v[left]==v[right]
            joint=partial[left]*partial[right]
            a,b=left[use],right[use]
            joint[use]=np.einsum('ij,ij,ij->i',q[a],q[b],m[a])
            both+=weight*joint
    var=second-mean*mean
    assert np.all(var>=-1.e-13)
    if both is None:return mean,var.clip(min=0.)
    cov=both-mean[left]*mean[right]
    assert np.all(cov**2<=var[left]*var[right]+1.e-14)
    return mean,var.clip(min=0.),cov
