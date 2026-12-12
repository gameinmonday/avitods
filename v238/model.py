"""Fit opening weights and relative conversion odds in a two-colour subset model."""
from v238.material import NAMES,np,frequency,mixture,ideal,labels,per_query,aggregate
from v238.assign import assign
from scipy.optimize import minimize

def prior():
    n=len(NAMES)
    m=np.zeros((2,n))
    m[0,0]=.5        # calibration from D0–2 diagnostic
    m[1,2]=.75       # partial trust in V6 conditional contact log odds
    sd=np.full((2,n),.25)
    sd[0]=.025
    sd[0,0]=.15;sd[0,1:3]=.08
    sd[0,10:15]=.06
    sd[1,0]=.15;sd[1,2]=.55
    sd[1,10:15]=.40
    return m,sd
def fit(records):
    cat=lambda k:np.concatenate([r[k] for r in records])
    count=cat('counts')
    y=cat('y')
    sizes=cat('sizes')
    group=cat('group')
    end=np.cumsum(sizes).astype(np.int32)
    assert end[-1]==len(y)
    x=cat('x').astype(np.float64)
    open_y=(y==1).astype(float);contact_y=(y==3).astype(float)
    obs=1./ideal(count)
    obs/=obs.mean()
    w=np.repeat(obs,sizes)
    center,sd=prior()
    n=len(NAMES)
    def loss(a):
        u=(center+sd*a.reshape(2,n))
        lo=x@u[0];lc=lo+x@u[1]
        po,pc,lz=assign(end,lo,lc,counts=count)
        obj=float(lz@obs-(w*open_y)@lo-(w*contact_y)@lc+.5*a@a)
        o=w*(po-open_y);c=w*(pc-contact_y)
        grad=sd*np.vstack([x.T@(o+c),x.T@c])
        return obj,grad.ravel()+a
    zero=np.zeros(2*n)
    initial=loss(zero)[0]
    opt=minimize(loss,zero,jac=True,method='L-BFGS-B',options=dict(ftol=1.e-13,gtol=1.e-6,maxiter=150))
    if not opt.success:raise RuntimeError(opt.message)
    assert opt.fun<initial
    # Finite differences of exact gradients at the optimum give the local
    # observed information matrix. The Gaussian prior identifies all directions.
    step=1.e-4
    hessian=np.stack([(loss(opt.x+v*step)[1]-opt.jac)/step for v in np.eye(2*n)])
    observed=(hessian+hessian.T)*.5
    assert np.min(np.linalg.eigvalsh(observed))>.99
    cov=np.linalg.inv(observed)*sd.ravel()[:,None]*sd.ravel()[None,:]
    coef=center+sd*opt.x.reshape(2,n)
    assert .05<coef[0,0]<2.
    return dict(coef=coef,posterior=cov[n:,n:],table=frequency(count,group),
                n=len(sizes),rows=len(y),opens=int(open_y.sum()),contacts=int(contact_y.sum()),
                loss=opt.fun,prior_loss=initial,iterations=int(opt.nit),tail=int(((count.sum(1)>10)|(count[:,1]>3)).sum()))
def report(model):
    m={k:v for k,v in model.items() if not isinstance(v,np.ndarray)}
    m['coefficients']={name:dict(open=float(o),contact_contrast=float(c),sd=float(s))
             for name,o,c,s in zip(NAMES,*model['coef'],np.sqrt(np.diag(model['posterior'])))}
    return m

def forecast(model,x):
    beta=model['coef'][0,0]
    op=x@model['coef'][0]
    z=x@model['coef'][1]
    # Approximate logistic-normal attenuation, with a row-level Laplace variance.
    variance=np.maximum(0.,np.einsum('ij,ij->i',x@model['posterior'],x))
    mark=z/np.sqrt(1.+np.pi*variance/8.)
    return beta,op,mark,np.sqrt(variance)
def components(b,x,g,model):
    end=np.cumsum(b.sizes)
    beta,op,mark,sd=forecast(model,x)
    prior,neutral=mixture(b,g,model['table'])
    o,c,_=assign(end,op,op+mark,weights=prior)
    a,d,_=assign(end,op,op+mark,weights=neutral)
    base=x[:,0].astype(float)*beta
    u,v,_=assign(end,base,base,weights=neutral)
    A=a+d
    B=u+v
    Y=o+3*c
    assert np.all((A>0)&(B>0)&(Y>0)) and np.isfinite(Y).all()
    # Check that every predicted assignment conserves the prior weighted mass.
    no,nc=np.indices(prior.shape[1:])
    for values,expected in [(o,no*prior),(c,nc*prior),(A,(no+nc)*neutral),(B,(no+nc)*neutral)]:
        np.testing.assert_allclose(per_query(b,values),expected.sum(axis=(1,2)),atol=5.e-13,rtol=0.)
    effect=np.log(Y/A)/beta
    engagement=np.log(A/B)/beta
    def center(v):return v-aggregate(b,per_query(b,A*v)/per_query(b,A))
    return dict(effect=center(effect),engagement=center(engagement),mark=mark,sd=sd,contact=c,active=A,value=Y)

def variants(t):
    m=t['effect'];act=t['engagement'];signal=t['mark']
    # Preserve the boundary meaning of a mark-only effect. A single observed
    # action in the predictive mixture contributes zero direct mark effect.
    credible=(abs(signal)>t['sd'])&(m*signal>0)
    align=act*m>0
    return dict(mark=m,credible=m*credible,parallel=m*align,total=.25*(act+m),activity=.25*act,
         corroborated=(m+.25*act)*align)

def metrics(b,x,model,day):
    # No label-dependent quantity from here is used for prediction.
    count=labels(b)
    eligible=(count[:,0]>0)&(count[:,1]>0)
    selected=aggregate(b,eligible)&(b.d.y>0)
    sizes=count[eligible].sum(1)
    y=b.d.y[selected]
    beta,op,mark,sd=forecast(model,x)
    result=[]
    for term,z in [('neutral',np.zeros(len(x))),('v6',x[:,2].astype(float)),('learned',mark)]:
        sel=z[selected]
        end=sizes.cumsum()
        po,pc,lz=assign(end,np.zeros(len(y)),sel,counts=count[eligible])
        nll=lz.sum()-sel[y==3].sum()
        # Conditional mark allocation among all clicked cards. This score
        # removes differences in overall query propensity to contact.
        result.append(dict(day=day,term=term,n=len(sizes),contacts=int((y==3).sum()),
            nll=nll/len(sizes),brier=np.mean((pc-(y==3))**2)))
    return result
