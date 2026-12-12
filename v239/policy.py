"""Neural score offsets, IDCG-aware decomposition, adjacent-pair evidence."""
from v239.material import np,inputs,priors,context,per_query,aggregate,BASE
from v239.model import forecast
from v238.material import mixture
from v238.assign import assign
from v237.model import pair_swaps,edges

def decompose(b,s,pri,g,table,pred):
    mean=pred.mean(0,dtype=np.float64)
    act=pri[:,0]+.20*mean[:,0]
    mark=pri[:,1]+.50*mean[:,1]
    lo=act-np.logaddexp(0.,mark)
    lc=lo+mark
    end=np.cumsum(b.sizes)
    weighted,reset=mixture(b,g,table)
    o,c,_=assign(end,lo,lc,weights=weighted)
    u,v,_=assign(end,lo,lc,weights=reset)
    old=BASE*(s-aggregate(b,per_query(b,s)/b.sizes))
    a,d,_=assign(end,old,old,weights=reset)
    utility=o+3.*c
    A=u+v
    B=a+d
    assert np.all((utility>0)&(A>0)&(B>0))
    np.testing.assert_allclose(per_query(b,A),per_query(b,B),rtol=0.,atol=5.e-13)
    # Differences are used only within a slate. Centering cancels in each pair.
    return dict(m=np.log(utility/A)/BASE,e=np.log(A/B)/BASE,active=A,mark=mark)

def evidence(b,s,t,pri,pred):
    i,j,r=edges(b,s,maximum=9)
    q=t['m'][j]-t['m'][i]
    e=t['e'][j]-t['e'][i]
    merit=q+.25*e-(s[i]-s[j])
    ok=(q>0)&(e>0)&(merit>0)
    i=i[ok];j=j[ok];r=r[ok];merit=merit[ok]
    diff=pred[:,j].astype(np.float64)-pred[:,i]
    act=pri[j,0]-pri[i,0]+.20*diff[:,:,0]
    mark=pri[j,1]-pri[i,1]+.50*diff[:,:,1]
    repeat=diff[:,:,2]
    confident=mark.mean(0)>mark.std(0)
    certain=confident&(act.mean(0)>act.std(0))
    opposite=repeat.mean(0)<-repeat.std(0)
    aligned=repeat.mean(0)>repeat.std(0)
    mass=(t['active'][j]+t['active'][i])*(1./np.log2(1+r)-1./np.log2(2+r))
    return dict(i=i,j=j,r=r,mass=mass,merit=merit,
        pair=np.ones(len(i),bool),confident=confident,certain=certain,
        decisive=opposite&confident,interest=aligned&confident)

def predictions(b,s,x,h,model,which):
    pri=priors(b,s,h)
    pred=forecast(x,model[which])
    t=decompose(b,s,pri,context(b,h),model['table'],pred)
    return evidence(b,s,t,pri,pred),pred
def apply(b,s,t,name,first=1):
    merit=np.where(t[name],t['merit'],-np.inf)
    return pair_swaps(b,s,t,merit,first,9)
