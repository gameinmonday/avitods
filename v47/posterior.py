"""Empirical Bayes residuals of frozen, out-of-sample V45 per-item gains with a 24h maturity gap."""
from v42.returning import ROOT,write,digest,reference,Boundary,sample40,frame,compare40,np,pd
from v45.catalog import variants as catalogue
from v46.protect import against45
from v41.template import combine
from v9.history_shift import keys
from evaluate import PreparedNDCG
OUT=ROOT/'results_v47/posterior'
SPEC={'primary':'posterior','schedule':{'0':[],'1':[],'2':[0],'3':[0,1],'4':[0,1,2],'test':[0,1,2,3,4]},
  'source':'Within each active historical list allocate normalized gain with V45 softmax. Fit temperature by search context on that past date, then compare the actual gain with that estimate. Discount past evidence by date distance. No future labels in any scored query.',
  'update':'Gamma-Poisson posterior mean lift with a prior of 1.5 gain for item, 3 for category/title, 1.1 for query/item. Damp and clip. An item receives no change when its key has no evidence.',
  'acceptance':'D2, D3, D4 each positive, >=3 of 5 D3 parts, weighted late and pooled positive vs V45. D0 and D1 unchanged.'}
def codes(b,a):
    part='test' if b.d.name=='test' else 'train'
    item=keys(part)[b.d.rows]
    title,q=[np.load(ROOT/f'nn_cache/{part}_{k}.npy',mmap_mode='r')[b.d.rows] for k in ('title','query')]
    return np.stack([item,combine(title,a[:,3]),combine(item,q)],axis=1)
def frozen(b):
    a,base,v40=sample40(b)
    v=v40+catalogue(b,a,base)['catalog']
    return a,base,v40,v
def history(b,a,v,k):
    from scipy.optimize import minimize
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    valid=(m.ideal>0)&(b.sizes>1);use=np.repeat(valid,b.sizes)
    v=v[use];y=b.d.y[use]/np.repeat(m.ideal[valid],b.sizes[valid])
    n=b.sizes[valid];starts=np.cumsum(n)-n
    z=a[b.starts[valid]]
    x=np.column_stack([np.ones(len(z)),np.log(n/35.),np.log((z[:,20]+.007)/(.02+z[:,19])),z[:,19]*5])
    total=np.add.reduceat(y,starts)
    def predict(c,grad=False):
        r=x@c
        logit=v*np.repeat(np.exp(r.clip(-2.,.5)),n)
        val=np.exp(logit);norm=np.add.reduceat(val,starts)
        est=val*np.repeat(total/norm,n)
        if not grad:return est
        cost=total@np.log(norm)-logit@y+5*c@c
        g=x.T@(np.add.reduceat((est-y)*logit,starts)*((r>-2)&(r<.5)))+10*c
        return cost,g
    fit=minimize(lambda c:predict(c,True),np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    if not fit.success:raise ValueError(fit.message)
    expected=predict(fit.x)
    np.testing.assert_allclose(np.add.reduceat(expected,starts),total,atol=1e-10)
    return k[use],y,expected
def update(k,history,day):
    allowed=SPEC['schedule'][str(day)]
    out=np.zeros((len(k),3))
    if allowed:
        dates=8 if str(day)=='test' else day
        source=np.concatenate([history[j][0] for j in allowed])
        actual,est=[np.concatenate([history[j][i]*2**(-(dates-j-2)/7) for j in allowed]) for i in (1,2)]
        for ix,smooth in enumerate((1.5,3.,1.1)):
            key,inv=np.unique(source[:,ix],return_inverse=True)
            code=np.searchsorted(key,k[:,ix]).clip(max=len(key)-1)
            present=key[code]==k[:,ix]
            y,e=[np.bincount(inv,weights=w)[code] for w in (actual,est)]
            out[:,ix]=np.log((y+smooth)/(e+smooth))*present
    def cap(x):return np.clip(x,-.19,.19)
    return dict(posterior=cap(out@np.array([.24,.13,.13])),listing=cap(.35*out[:,0]),name_only=cap(.25*out[:,1]))
def main():
    write(OUT/'choice.json',{**SPEC,'sha256':digest(ROOT/'v47/posterior.py')})
    ref=reference();rows=[];past=[]
    for day in range(5):
        b=Boundary(day,labels=True)
        a,_,v40,v=frozen(b);k=codes(b,a)
        updates=update(k,past,day)
        f=frame(b,dict(v40=v40,**{key:v+val for key,val in updates.items()}),ref)
        rows.append(f)
        past.append(history(b,a,v,k))
        print(day,'supported rows',int(np.count_nonzero(updates['posterior'])),flush=True)
        del a,b
    compare40(pd.concat(rows,ignore_index=True),list(updates),OUT)
    against45(OUT,list(updates))
if __name__=='__main__':main()
