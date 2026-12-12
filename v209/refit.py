"""Refit the proxy for co-posted items on all historical dates, without target."""
from v204.fit import ROOT,cache,np,OUT as PRE,build,blocks,ptr,digest,D,FEATURES,BANDS,BASIS,json
from v186.context import write
OUT=ROOT/'results_v209/learn'
def fit():
    from sklearn.linear_model import LogisticRegression
    import sklearn
    PRE.mkdir(exist_ok=True,parents=True)
    f=build()
    n=100000
    train=np.empty((n,2,D),np.float32)
    gr=np.empty(n,np.int32)
    xx=[];hist=[]
    for _,day,g,a in blocks():
        size=f(*a,None,None,None,n,ptr(train),ptr(gr))
        assert 0<=size<=n
        xx.append(train[:size].copy())
        hist.append(day[gr[:size]])
    x=np.concatenate(xx)
    d=np.concatenate(hist)
    assert len(x)==len(d) and set(np.unique(d))==set(range(5))
    model=LogisticRegression(C=.05,max_iter=400,tol=1.e-6).fit(x.reshape(-1,D),np.tile(np.array([1,0]),len(x)))
    assert model.n_iter_[0]<400
    params=np.r_[model.coef_[0],model.intercept_[0]]
    meta=dict(inputs={p:digest(ROOT/p) for p in ['v209/refit.py','v204/fit.py','v204/pairs.cpp']},
         fields=FEATURES+['intercept'],version=sklearn.__version__,iterations=int(model.n_iter_[0]),
         counts=np.bincount(d).tolist(),weights=params.tolist())
    write(OUT/'weights.json',meta)
    print('fit',meta['counts'],meta['iterations'],digest(OUT/'weights.json'))
def infer(path):
    PRE.mkdir(exist_ok=True,parents=True)
    config=json.loads(path.read_text())
    for p,h in config['inputs'].items():assert digest(ROOT/p)==h
    assert config['fields']==FEATURES+['intercept']
    beta=np.ascontiguousarray(config['weights'],dtype=np.float64)
    assert beta.shape==(D+1,)
    f=build()
    n=len(cache('g','test'))
    out=np.zeros((n,len(BANDS),len(BASIS)),dtype=np.uint8)
    for sl,day,g,args in blocks('test'):
        use=np.zeros(len(g),dtype=np.int32)
        assert f(*args,ptr(use),ptr(beta),ptr(out[sl]),0,None,None)==0
    return out
if __name__=='__main__':fit()
