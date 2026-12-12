"""Conditional choice among V183 top-16 candidates, for early diagnostics only."""
import ctypes, tempfile,subprocess
from v186.context import ROOT,current,np,pd,PreparedNDCG,dataset
from scipy.special import expit
from scipy.optimize import minimize
OUT=ROOT/'results_v188'
WORDS=ROOT/'results_v31/intent'
CPP=ROOT/'v188/peers.cpp'
CLASSES=['long','same','less','more','shared','single']
def build():
    with tempfile.TemporaryDirectory(dir=OUT) as d:
        path=d+'/peers.so'
        subprocess.run(['g++','-fPIC','-shared','-O3','-std=c++17',str(CPP),'-o',path],check=True)
        f=ctypes.CDLL(path).count
    f.argtypes=[ctypes.c_int64]+[ctypes.c_void_p]*5
    f.restype=None
    return f
def counts(b,a,f):
    split='test' if b.d.name=='test' else 'train'
    t=np.load(ROOT/f'results_v41/title/signatures_{split}.npy',mmap_mode='r')[b.d.rows,0]
    mods=np.load(WORDS/f'{split}_modifiers.npy',mmap_mode='r')[b.d.rows]
    r=np.zeros((len(t),6,3,2),dtype=np.uint8)
    args=[np.ascontiguousarray(np.r_[b.starts,len(t)],dtype=np.int64),np.ascontiguousarray(mods,np.int32),np.ascontiguousarray(t,np.uint64),np.ascontiguousarray(a[:,[0,1,2,8]],np.float32),r]
    assert mods.shape==(len(t),12) and max(b.sizes)<=255
    f(len(b.starts),*[x.ctypes.data for x in args])
    assert not r[a[:,8]>0].any()
    return r
def pairs(b,a,z):
    # Compare all discordant outcomes with exactly one action in the pair.
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    order=np.lexsort((b.d.item,-z,b.d.group))
    rank=np.empty_like(order)
    rank[order]=np.arange(len(order))-np.repeat(b.starts,b.sizes)
    q=np.repeat(np.arange(len(b.starts)),b.sizes)
    active=np.flatnonzero((rank<16)&(b.d.y>0))
    left=np.repeat(active,16);g=q[left];pos=np.tile(np.arange(16),len(active))
    ok=pos<b.sizes[g];right=order[b.starts[g[ok]]+pos[ok]]
    left=left[ok];keep=(b.d.y[right]==0)
    left=left[keep];right=right[keep]
    group=q[left]
    weight=b.d.y[left]/m.ideal[group]/np.bincount(left)[left]
    base=np.stack([z,np.log(.02+a[:,0]),np.log1p(a[:,2]),np.log1p(a[:,1]),(a[:,8]>0).astype(float)],axis=1)
    x=base[left]-base[right]
    def objective(beta):
        v=x@beta
        return weight@np.logaddexp(0.,-v),-x.T@(weight*expit(-v))
    beta=minimize(objective,np.array([.7,0.,0.,0.,0.]),method='BFGS',jac=True).x
    return left,right,group,weight,expit(x@beta),beta
def day(d,f):
    assert d in (0,1,2)
    b,a,z=dataset(d)
    base=current(b,a,z)[0]
    p=counts(b,a,f)
    i,j,g,w,prob,beta=pairs(b,a,base)
    print('day',d,'observations',len(i),'offset',beta,flush=True)
    rows=[]
    def effect(kind,x):
        diff=x[i].astype(float)-x[j]
        grad=w*(1.-prob)*diff
        var=w*prob*(1.-prob)*diff*diff
        rows.append(dict(day=d,feature=kind,n=int((diff!=0).sum()),observed=w@x[i],mass=float((w*prob)@(x[i].astype(float)-x[j])+w@x[j]),score=float(grad.sum()),curvature=float(var.sum()),query_var=float(np.square(np.bincount(g,weights=grad)).sum())))
    for kind,ix in [*zip(CLASSES,[[t] for t in range(len(CLASSES))]),('paraphrase',[1,2,3,4]),('all',list(range(6)))]:
        block=p[:,ix].sum(axis=1)
        for key,sub in [('cheaper',block[:,0]),('equal',block[:,1]),('dearer',block[:,2]),('any',block.sum(1))]:
            n=sub.sum(axis=1)
            for suffix,feat in [('one',n==1),('many',n>=2),('newer',sub[:,1]>=1),('older',sub[:,0]>=1),('any',n>=1)]:
                effect(f'{kind}_{key}_{suffix}',feat)
    return rows
if __name__=='__main__':
    f=build()
    data=pd.DataFrame([r for k in range(3) for r in day(k,f)])
    data.to_csv(OUT/'daily.csv',index=False)
    agg=data.drop(columns='day').groupby('feature').sum()
    agg['z']=agg.score/np.sqrt(agg.query_var)
    agg['beta']=agg.score/agg.curvature
    agg=agg.join(data.pivot(index='feature',columns='day',values='score'))
    agg.to_csv(OUT/'early.csv')
    print(agg.query('n>200').sort_values('z').iloc[np.r_[0:15,-10:0]].round(3).to_string())
