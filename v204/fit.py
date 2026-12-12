"""Estimate within-slate co-posting propensity from title and price, without labels."""
from pathlib import Path
import tempfile,subprocess,ctypes,json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v204'
CACHE=Path('/dev/shm/avito204')
CPP=ROOT/'v204/pairs.cpp'
D=48
BANDS=['90s_1h','1h_1d','1d_30d','30d_plus']
BASIS=['any','many','cheaper','dearer','equal','better','worse','newer','older','cheapbetter','cheapworse','dearbetter','dearworse','eqbetter','eqworse','cheapnew','dearold','identical','varied']
FEATURES='same_n adjacent_n frac_n same_len near_len six_len spaces upper multiupper latin digits hasdigits no_digits punct bothpunct same_marks many_marks layout prefix1 prefix2 prefix3 prefix4 suffix1 suffix2 suffix3 both_edges one_gap two_gaps identical raw match shape initial tokenlen numeric_kind adjacent shape_all initial_all digitmask_all tokenlen_all price oddprice odd_both end100 end1000 ratio near75 near90'.split()
assert len(FEATURES)==D and len(BASIS)==19

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for buf in iter(lambda:f.read(1<<20),b''):h.update(buf)
    return h.hexdigest()
def build():
    with tempfile.TemporaryDirectory(dir=OUT) as d:
        path=d+'/pairs.so'
        subprocess.run(['g++','-fPIC','-shared','-O3','-Wall','-std=c++17',str(CPP),'-o',path],check=True)
        f=ctypes.CDLL(path).run
    i=ctypes.c_int;p=ctypes.c_void_p
    f.argtypes=[ctypes.c_int64,p,p,i,p,p,p,p,i,p,p]
    f.restype=i
    return f
def cache(name,part='train'):return np.load(ROOT/f'cache/{name}_{part}.npy',mmap_mode='r')
def ptr(a):return a.ctypes.data if a is not None else None
def blocks(part='train'):
    x=cache('X',part);g=cache('g',part);day=cache('day',part)
    start=0;carry=np.empty(0,dtype=object)
    for batch in pd.read_csv(ROOT/f'data/{part}.csv.gz',usecols=['title'],keep_default_na=False,chunksize=60000):
        raw=np.concatenate([carry,batch.title.to_numpy()])
        end=start+len(raw)
        if end<len(g) and g[end-1]==g[end]:
            end=start+np.searchsorted(g[start:end],g[end])
        sl=slice(start,end)
        title=np.ascontiguousarray(raw[:end-start],dtype=np.str_)
        width=title.dtype.itemsize//4
        data=np.ascontiguousarray(x[sl,:][:,[0,1,2,4]],dtype=np.float32)
        st=np.ascontiguousarray(np.r_[0,np.flatnonzero(np.diff(g[sl]))+1,len(title)],dtype=np.int32)
        assert np.all(np.diff(st)>0) and np.all(np.diff(st)<=256)
        assert np.array_equal(np.repeat(day[sl][st[:-1]],np.diff(st)),day[sl])
        yield sl,day[sl][st[:-1]],g[sl][st[:-1]],(len(st)-1,ptr(st),ptr(title),width,ptr(data))
        carry=raw[end-start:]
        start=end
    assert start==len(g) and not len(carry)

def learn(f):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    # Positive/control balanced pairs. Both members of a search always stay together.
    n=100000
    train=np.empty((n,2,D),np.float32);gr=np.empty(n,np.int32)
    xx=[];days=[];halves=[]
    for _,day,g,a in blocks():
        size=f(*a,None,None,None,n,ptr(train),ptr(gr))
        assert 0<=size<=n,size
        ix=gr[:size]
        xx.append(train[:size].copy());days.append(day[ix]);halves.append(g[ix]%2)
    x=np.concatenate(xx);d=np.concatenate(days);half=np.concatenate(halves);del xx
    y=np.array([1,0])
    print('positive pairs by day (two orientations)',np.bincount(d),flush=True)
    coef=[];stats=[]
    for k,(fit,ev) in enumerate([((d==0)&(half==1),(d==0)&(half==0)),((d==0)&(half==0),(d==0)&(half==1)),(d==0,d==1),(d<2,d==2),(d<3,d>=3)]):
        model=LogisticRegression(C=.05,max_iter=400,tol=1.e-6).fit(x[fit].reshape(-1,D),np.tile(y,fit.sum()))
        coef.append(np.r_[model.coef_[0],model.intercept_[0]])
        p=model.decision_function(x[ev].reshape(-1,D)).reshape(-1,2)
        stats.append(dict(fit=k,pairs=int(fit.sum()),eval_pairs=len(p),auc=roc_auc_score(np.tile(y,len(p)),p.ravel()),
                          concordance=np.mean(p[:,0]>p[:,1])+.5*np.mean(p[:,0]==p[:,1]),
                          pos_median=np.median(p[:,0]),neg_median=np.median(p[:,1]),pos_90=np.quantile(p[:,0],.9),neg_99=np.quantile(p[:,1],.99)))
        print(stats[-1],flush=True)
    pd.DataFrame(stats).to_csv(OUT/'proxy.csv',index=False)
    pd.DataFrame(coef,columns=[*FEATURES,'intercept']).to_csv(OUT/'coefs.csv',index=False)
    return np.ascontiguousarray(coef,dtype=np.float64)
def infer(f,beta):
    n=len(cache('g'))
    out=np.lib.format.open_memmap(CACHE/'proxy.npy',mode='w+',dtype=np.uint8,shape=(n,len(BANDS),len(BASIS)))
    gap=np.lib.format.open_memmap(CACHE/'gap.npy',mode='w+',dtype=np.uint8,shape=(int(np.sum(cache('day')==4)),len(BANDS),len(BASIS)))
    pos=0
    for sl,day,g,args in blocks():
        use=np.ascontiguousarray(np.where(day==0,g%2,np.minimum(day+1,4)),dtype=np.int32)
        assert np.all((use>=0)&(use<len(beta)))
        values=np.zeros_like(out[sl],subok=False)
        assert f(*args,ptr(use),ptr(beta),ptr(values),0,None,None)==0
        out[sl]=values
        # Audit three-day gap with posting model fitted only on D0.
        cold=cache('day')[sl]==4
        if cold.any():
            use[:]=2
            values.fill(0)
            assert f(*args,ptr(use),ptr(beta),ptr(values),0,None,None)==0
            gap[pos:pos+cold.sum()]=values[cold];pos+=cold.sum()
    assert pos==len(gap)
    out.flush();gap.flush()
    np.testing.assert_array_equal(np.load(CACHE/'gap.npy',mmap_mode='r').shape,gap.shape)
    for tag in ['proxy','gap']:
        data=np.load(CACHE/f'{tag}.npy',mmap_mode='r')
        print(tag,data.shape,np.quantile(data[:,:,0].max(axis=1),[.25,.5,.75,.9,.95,.99,.995,1]),flush=True)
def main():
    OUT.mkdir(exist_ok=True,parents=True);CACHE.mkdir(exist_ok=True,parents=True)
    f=build();beta=learn(f);infer(f,beta)
    manifest={str(p.relative_to(ROOT)):digest(p) for p in [CPP,ROOT/'v204/fit.py',OUT/'coefs.csv']}
    manifest.update({k:digest(CACHE/f'{k}.npy') for k in ('proxy','gap')})
    (OUT/'proxy.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
