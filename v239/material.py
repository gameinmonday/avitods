"""Query-level inputs and three conditional subset tasks. Only past labels enter fit."""
from v239.diagnose import ROOT,OUT,np,FEATURES,signals
from v237.diagnose import graph,forecasts
from v238.material import labels,ideal,context,frequency,per_query,aggregate
from scipy.special import expit
BASE=.55
TERMS=FEATURES[:-2]
SCALE=np.array([.6,.6,.6,.4,.25,.5,.6,.6,.6,.5,.5,.5,.5,.4,.4,.4,.4,.4,.4,.4,.4,.6,.4,.4,1.,1.],np.float32)
assert len(SCALE)==len(TERMS)==26

def center(b,v):
    return v-aggregate(b,per_query(b,v)/b.sizes)
def inputs(b,a):
    # No pCTR, item-view history or model outputs enter the shared network.
    # Only the main task's offset uses the incumbent and V6 predictions.
    x=np.empty((len(a),len(TERMS)),np.float32)
    for start in range(0,len(a),60000):
        end=min(start+60000,len(a))
        ix=np.arange(start,end)
        x[ix]=signals(b,a,ix)[:,:len(TERMS)]
    for k in range(len(TERMS)):
        x[:,k]=(center(b,x[:,k])/SCALE[k]).clip(-3.,3.)
    assert np.isfinite(x).all()
    return x
def priors(b,s,h):
    p=h.mean(0,dtype=np.float64).clip(min=1.e-10)
    a=np.log(p[:,1]+p[:,2])-np.log(p[:,0])
    c=np.log(p[:,2])-np.log(p[:,1])
    raw=center(b,s)
    residual=.125*(center(b,a)-.5*raw)
    return np.column_stack([BASE*raw+residual,c])
def nuisance(a,sel):
    u=a[sel]
    lag=np.nan_to_num(u[:,10],nan=1.e5).clip(min=0.)
    age=(24.*u[:,2]-3.-lag).clip(min=0.)
    return np.column_stack([np.exp(-lag/48.),np.exp(-age/24.),np.log1p(age)/5.]).astype('float32')

def task(b,x,prior,mask,y,weight):
    indices=np.flatnonzero(mask)
    groups,inv,sizes=np.unique(b.d.group[indices],return_inverse=True,return_counts=True)
    q=np.searchsorted(b.d.group[b.starts],groups)
    active=y[indices]
    def count(k):return np.bincount(inv,weights=(active==k)).astype(np.int32)
    o=count(1);c=count(3)
    mixed=((o+c)>0)&((o<sizes)&(c<sizes))
    keep=indices[mixed[inv]]
    q=q[mixed]
    assert len(keep)==sizes[mixed].sum()
    return dict(x=x[keep],prior=prior[keep],y=y[keep],sizes=sizes[mixed],
            count=np.column_stack([o[mixed],c[mixed]]),group=q,weight=weight[q])

def record(b,a,s,h,x):
    y=b.d.y
    _,rank=graph(b,s)
    count=labels(b)
    pos=count.sum(1)>0
    weight=1./ideal(count).clip(min=1.)
    prior=priors(b,s,h)
    repeat=(a[:,8]>=2).astype(np.int8)
    nuisance_index=np.flatnonzero(a[:,8]>0)
    aux=np.zeros((len(a),3),np.float32)
    aux[nuisance_index]=nuisance(a,nuisance_index)
    return dict(n=len(b.starts),counts=count[pos],groups=context(b,h)[pos],
        engaged=task(b,x,prior,rank<10,y,weight),
        conversion=task(b,x,prior,y>0,(y==3).astype(np.int8),weight),
        repeat=task(b,x,aux,a[:,8]>0,repeat,np.ones(len(b.starts))))

def history(day):
    from v233.base import current,dataset
    b,a,z=dataset(day)
    h=forecasts(b)
    return record(b,a,current(b,a,z),h,inputs(b,a))
def combine(records):
    sizes=[v['n'] for v in records]
    offsets=np.cumsum(sizes)-sizes
    def cat(key):return np.concatenate([r[key] for r in records])
    table=frequency(cat('counts'),cat('groups'))
    data={}
    for task_name in ['engaged','conversion','repeat']:
        records0=[v[task_name] for v in records]
        values={k:np.concatenate([v[k] for v in records0]) for k in records0[0] if k!='group'}
        values['group']=np.concatenate([v['group']+offset for v,offset in zip(records0,offsets)])
        values['end']=values['sizes'].cumsum().astype(np.int32)
        assert len(values['x'])==values['end'][-1]
        data[task_name]=values
    return data,table,sum(sizes)
