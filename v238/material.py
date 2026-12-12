"""Chronological model inputs, within-query contrasts and count smoothing."""
from v238.assign import ROOT,np
from v237.diagnose import discount,forecasts

NAMES=['v225','v6_activity','v6_conversion','pctr','low_price','high_price','price_rank',
       'near_personal','outlier_personal','age','fresh','after_last','seen','returning',
       'newer_than_return','new_tag','local_winner','first','precision','complete',
       'number_mismatch','offer','duplicates','local_price','rare_term','noise_mark']
def per_query(b,x):
    return np.add.reduceat(x,b.starts,axis=0,dtype=np.float64)
def aggregate(b,x):return np.repeat(x,b.sizes,axis=0)
def context(b,hp):
    p=hp.mean(0,dtype=np.float64)
    act=p[:,1]+p[:,2]
    strength=per_query(b,act)
    cond=per_query(b,p[:,2])/np.maximum(strength,1.e-9)
    i=np.searchsorted([.3,.55,.9,1.4],strength,side='right')
    j=np.searchsorted([.019,.025,.032],cond,side='right')
    return i*4+j

def inputs(b,a,s,hp):
    part='test' if b.d.name=='test' else 'train'
    text=np.load(ROOT/f'cache/text_{part}.npy',mmap_mode='r')[b.d.rows]
    nearby=np.load(ROOT/f'cache/context_{part}.npy',mmap_mode='r')[b.d.rows]
    age=a[:,2]
    p=hp.mean(0,dtype=np.float64)
    act=p[:,1]+p[:,2]
    logit=np.log(act.clip(min=1.e-10))-np.log(p[:,0].clip(min=1.e-10))
    mark=np.log(p[:,2].clip(min=1.e-10))-np.log(p[:,1].clip(min=1.e-10))
    hlog=np.log(hp[:,:,2].clip(min=1.e-10))-np.log(hp[:,:,1].clip(min=1.e-10))
    center=s-aggregate(b,per_query(b,s)/b.sizes)
    logit-=aggregate(b,per_query(b,logit)/b.sizes)
    price=(np.log1p(a[:,1])-a[:,26]).clip(-3.,3.)
    pay=np.where(np.isfinite(a[:,14]),abs(a[:,14]),0.)
    seen=a[:,8]>0
    lag=np.nan_to_num(a[:,10],nan=1.e6)
    latest=np.minimum.reduceat(np.where(seen,lag,1.e6),b.starts)
    newer=(age*24<aggregate(b,latest))&(aggregate(b,latest)<1.e5)
    valid=a[:,9]>0
    features=[center,logit-.5*center,mark+3.7,(a[:,0]-a[:,19])*6,
         np.maximum(-price-.35,0.),np.maximum(price-.35,0.),a[:,23]-.5,
         valid*np.exp(-pay*3.),valid*np.maximum(pay-1.,0.),
         (np.log1p(age)-4.)/2.,age<1,valid&(age*24<a[:,12]),seen,
         seen*np.exp(-lag/48.),newer,text[:,27],a[:,39],
         text[:,14],text[:,10],text[:,19],(text[:,23]>0)&(text[:,25]<1.),
         np.maximum(text[:,30],text[:,31]),np.log1p(nearby[:,8]),nearby[:,10],
         1.-nearby[:,6],hlog.std(0)*4.]
    assert len(features)==len(NAMES)
    x=np.empty((len(s),len(features)),dtype=np.float32)
    for k,t in enumerate(features):
        q=np.nan_to_num(t.astype(float)).clip(-4.,4.) if k else t
        x[:,k]=q-aggregate(b,per_query(b,q)/b.sizes)
    assert np.isfinite(x).all()
    return x

def labels(b):
    y=b.d.y
    return np.column_stack([per_query(b,y==1),per_query(b,y==3)]).astype(np.int32)
def ideal(count):
    return discount(count.sum(1))+2.*discount(count[:,1])
def record(b,x,groups):
    count=labels(b)
    pos=count.sum(1)>0
    mask=aggregate(b,pos)
    return dict(x=x[mask],group=groups[pos],sizes=b.sizes[pos],
        counts=count[pos],y=b.d.y[mask])

def history(day):
    from v233.base import current,dataset
    b,a,z=dataset(day)
    h=forecasts(b)
    s=current(b,a,z)
    return record(b,inputs(b,a,s,h),context(b,h))

MAXO=10
MAXC=3
def frequency(counts,groups):
    # Approximate only the predictive count distribution. The fit itself keeps
    # every observed count, including contacts beyond the mixture's support.
    n=counts.sum(1).clip(max=MAXO)
    c=np.minimum(counts[:,1],MAXC)
    o=n-c
    assert (o>=0).all()
    raw=np.zeros((20,MAXO+1,MAXC+1))
    np.add.at(raw,(groups,o,c),1.)
    def prob(u):
        return u/u.sum(axis=(1,2),keepdims=True)
    total=prob(raw.sum(0,keepdims=True))
    broad=prob(raw.reshape(5,4,MAXO+1,MAXC+1).sum(1)+80.*total)
    return prob(raw+120.*np.repeat(broad,4,axis=0))

def mixture(b,groups,table):
    p=table[groups].copy()
    o,c=np.indices(table.shape[1:])
    p[o[None,:,:]+c[None,:,:]>b.sizes[:,None,None]]=0.
    p/=p.sum(axis=(1,2),keepdims=True)
    idcg=discount(o+c)+2.*discount(c)
    neutral=discount(o+c)
    return p/idcg.clip(min=1.),p/neutral.clip(min=1.)
