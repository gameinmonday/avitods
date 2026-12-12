"""Infer the shift in the offer set from two adjacent searches alone."""
from v82.protect import ROOT,np,changes,baseline,write
from v9.history_shift import keys
from v20.recent import previous
OUT=ROOT/'results_v103/transition'
def paired(b,a):
    prev,ok,dt=previous(b,a)
    group=np.repeat(np.arange(len(b.starts)),b.sizes)
    valid=ok&(dt>=2)&(dt<=1800)&(a[:,8]==a[prev,8])&(a[:,9]==a[prev,9])&(a[:,4]==a[prev,4])
    active=np.flatnonzero(valid)
    src=np.full(len(b.starts),-1)
    time=np.full(len(src),np.inf)
    if len(active):
        order=active[np.lexsort((group[prev[active]],group[active]))]
        x,y=group[order],group[prev[order]]
        loc=np.r_[0,np.flatnonzero((x[1:]!=x[:-1])|(y[1:]!=y[:-1]))+1]
        n=np.diff(np.r_[loc,len(order)])
        x,y=x[loc],y[loc]
        hi,lo=np.maximum.reduceat(dt[order],loc),np.minimum.reduceat(dt[order],loc)
        accept=np.flatnonzero((n>=2)&(hi-lo<=20.))
        if len(accept):
            seq=accept[np.lexsort((y[accept],-n[accept],hi[accept],x[accept]))]
            k=seq[np.r_[True,np.diff(x[seq])!=0]]
            src[x[k]]=y[k];time[x[k]]=hi[k]
    return src,time
def infer(b,a):
    src,time=paired(b,a)
    part='test' if b.d.name=='test' else 'train'
    item=keys(part)[b.d.rows]
    words=np.load(ROOT/f'nn_cache/{part}_query.npy',mmap_mode='r')[b.d.rows[b.starts]]
    n=len(a)
    fields='enter period support overlap delay query pshift ashift pcross across ppos apos pprev aprev'
    result={k:np.zeros(n) for k in fields.split()}
    logp=np.log(np.maximum(1.,a[:,1].astype(float)))
    loga=np.log1p(a[:,2].astype(float)*24)
    for t in np.flatnonzero(src>=0):
        s=src[t]
        x=np.arange(b.starts[t],b.starts[t]+b.sizes[t])
        y=np.arange(b.starts[s],b.starts[s]+b.sizes[s])
        both,i,j=np.intersect1d(item[x],item[y],assume_unique=True,return_indices=True)
        # Reject any pair with another common item contradicting the direction of time.
        elapsed=(a[x[i],2].astype(float)-a[y[j],2])*86400
        if elapsed.min()<=0 or elapsed.max()-elapsed.min()>20:continue
        xv=np.ones(len(x),bool);xv[i]=False
        yv=np.ones(len(y),bool);yv[j]=False
        add=x[xv];drop=y[yv]
        if min(len(add),len(drop))<2:continue
        k=len(both)
        for name,v in [('enter',xv),('period',len(add)),('support',k),('overlap',k/len(x)),('delay',time[t]),('query',words[t]==words[s])]:
            result[name][x]=v
        for name,p in [('p',logp),('a',loga)]:
            # Project prior item ages forward to current search time.
            adjust=0 if name=='p' else time[t]/3600.
            old=p[drop] if name=='p' else np.log1p(a[drop,2].astype(float)*24+adjust)
            old_set=p[y] if name=='p' else np.log1p(a[y,2].astype(float)*24+adjust)
            now=p[add]
            if not np.all(np.isfinite(np.r_[old_set,p[x]])):continue
            result[name+'shift'][x]=np.sign(now[:,None]-old).mean()
            result[name+'cross'][x]=np.sign(now[:,None]-p[x[i]]).mean()
            result[name+'pos'][x]=np.sign(p[x,None]-p[x]).mean(1)
            result[name+'prev'][x]=np.sign(p[x,None]-old_set).mean(1)
    return result
