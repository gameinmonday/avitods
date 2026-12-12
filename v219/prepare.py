"""One local graph per query. Never use targets or another search in a graph."""
from pathlib import Path
from v204.fit import ROOT,blocks,ptr,np,pd,ctypes,subprocess,tempfile,cache,digest,json,FEATURES
OUT=ROOT/'results_v219'
TEMP=Path('/dev/shm/avito219')
KINDS='burst tied tail day longgap periodic near_seed far_seed near_fan far_fan far_fold faint crowd chain triangle tail_chain narrow both_edges'.split()
FLAGS='any many high very cheaper newer freshcheap same copy better freshhi cheaphi samehi copylo freshcheaphi weak'.split()
SOURCES=['v204/pairs.cpp','v204/fit.py','results_v204/coefs.csv','v219/graph.cpp','v219/prepare.py']
def function():
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        path=tmp+'/graph.so'
        subprocess.run(['g++','-O3','-Wall','-shared','-fPIC','-std=c++17',str(ROOT/'v219/graph.cpp'),'-o',path],check=True)
        f=ctypes.CDLL(path).graph
    i=ctypes.c_int;p=ctypes.c_void_p
    f.argtypes=[ctypes.c_int64,p,p,i,p,p,p,p];f.restype=i
    return f
def test(data,ref):
    # Reconstruct each of the V209 pair booleans exactly from our graph.
    v=data[:,KINDS.index('day')]
    for flag,col,t in [('copylo',17,60),('freshhi',7,90),('cheaphi',2,90),('samehi',4,90),('freshcheaphi',15,90),('high',0,90),('weak',0,60)]:
        val=(v&(1<<FLAGS.index(flag)))!=0
        np.testing.assert_array_equal(val,ref[:,:2,col].max(1)>=t)
def load(tag):
    return np.load(TEMP/f'{tag}.npy',mmap_mode='r')
def check():
    meta=json.loads((OUT/'manifest.json').read_text())
    assert meta['source']=={p:digest(ROOT/p) for p in SOURCES}
    for k,h in meta['data'].items():assert h==digest(TEMP/f'{k}.npy')
def make():
    OUT.mkdir(exist_ok=True,parents=True);TEMP.mkdir(exist_ok=True,parents=True)
    coef=pd.read_csv(ROOT/'results_v204/coefs.csv',float_precision='round_trip')
    assert list(coef)==FEATURES+['intercept']
    beta=np.ascontiguousarray(coef.to_numpy(),float)
    assert beta.shape==(5,49)
    n=len(cache('day'));ng=int(np.sum(cache('day')==4))
    a=np.lib.format.open_memmap(TEMP/'train.npy',mode='w+',dtype=np.uint16,shape=(n,len(KINDS)))
    gap=np.lib.format.open_memmap(TEMP/'gap.npy',mode='w+',dtype=np.uint16,shape=(ng,len(KINDS)))
    fn=function()
    j=0
    for sl,d,g,args in blocks():
        idx=np.ascontiguousarray(np.where(d==0,g%2,np.minimum(d+1,4)),np.int32)
        assert fn(*args,ptr(idx),ptr(beta),ptr(a[sl]))==0
        idx[:]=np.where(d==4,2,-1)
        tmp=np.zeros_like(a[sl],subok=False)
        assert fn(*args,ptr(idx),ptr(beta),ptr(tmp))==0
        rows=cache('day')[sl]==4
        gap[j:j+rows.sum()]=tmp[rows]
        j+=rows.sum()
    assert j==ng
    a.flush();gap.flush()
    for data,tag in [(a,'proxy'),(gap,'gap')]:
        ref=np.load(Path('/dev/shm/avito204')/f'{tag}.npy',mmap_mode='r')
        test(data,ref)
        print(tag,{k:int((v!=0).sum()) for k,v in zip(KINDS,data.T)},flush=True)
    meta=dict(source={p:digest(ROOT/p) for p in SOURCES},data={tag:digest(TEMP/f'{tag}.npy') for tag in ['train','gap']})
    (OUT/'manifest.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':make()
