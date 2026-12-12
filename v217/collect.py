"""Hold all candidate-pair descriptors in RAM. The sole proxy labels are posting-time differences."""
from v204.fit import ROOT,blocks,build,ptr,np,pd,ctypes,subprocess,tempfile,D,FEATURES,cache,digest,json
from v186.context import write
from pathlib import Path
import os
OUT=ROOT/'results_v217'
BASE=Path(os.environ.get('AVITO_PAIRS','/dev/shm/avito217'))
SRC=['v204/pairs.cpp','v204/fit.py','v217/collect.cpp','v217/collect.py']
def function():
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        path=tmp+'/collect.so'
        subprocess.run(['g++','-O3','-Wall','-shared','-fPIC','-std=c++17',str(ROOT/'v217/collect.cpp'),'-o',path],check=True)
        f=ctypes.CDLL(path).export_pairs
    i=ctypes.c_int;p=ctypes.c_void_p
    f.argtypes=[ctypes.c_int64,p,p,i,p,i,p,p]
    f.restype=i
    return f
def prepare():
    BASE.mkdir(parents=True,exist_ok=True,mode=0o700)
    OUT.mkdir(exist_ok=True,parents=True)
    f=build();fun=function()
    n=100000
    train=np.empty((n,2,D),np.float32)
    gr=np.empty(n,np.int32)
    buf=np.empty((n,D),np.float32)
    ids=np.empty((n,4),np.int32)
    x=[];k=[];z=[];rows=[]
    for sl,day,g,args in blocks():
        size=f(*args,None,None,None,n,ptr(train),ptr(gr))
        assert 0<=size<=n
        x.append(train[:size].copy());k.append(g[gr[:size]].copy())
        count=fun(*args,n,ptr(buf),ptr(ids))
        assert 0<=count<=n
        loc=ids[:count].copy()
        loc[:,0]=g[loc[:,0]]
        loc[:,1:3]+=sl.start
        z.append(buf[:count].copy());rows.append(loc)
    groups=cache('g')
    obj=dict(x=np.concatenate(x),g=np.concatenate(k),z=np.concatenate(z),pairs=np.concatenate(rows))
    for j in [1,2]:np.testing.assert_array_equal(groups[obj['pairs'][:,j]],obj['pairs'][:,0])
    assert len(obj['x'])==151092 and len(obj['z'])==432422
    meta=dict(inputs={p:digest(ROOT/p) for p in SRC},files={})
    for k,v in obj.items():
        path=BASE/f'{k}.npy'
        np.save(path,v)
        meta['files'][k]=dict(shape=list(v.shape),sha=digest(path))
        print(k,v.shape,flush=True)
    write(OUT/'inputs.json',meta)
def get():
    obj=json.loads((OUT/'inputs.json').read_text())
    assert obj['inputs']=={p:digest(ROOT/p) for p in SRC}
    files={}
    for key,info in obj['files'].items():
        path=BASE/f'{key}.npy'
        assert digest(path)==info['sha']
        files[key]=np.load(path,mmap_mode='r')
    return files
if __name__=='__main__':prepare()
