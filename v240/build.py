"""Chronological nearest neighbors from other listings. No action labels are read."""
from pathlib import Path
import ctypes as ct
import hashlib,json,os,subprocess,sys,time,resource
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v240/peers'
TEMP=ROOT/'results_v240/.scratch'
CACHE=Path(os.environ.get('AVITO_240','/dev/shm/avito240'))
TOKENS=Path(os.environ.get('AVITO_TEXT_CACHE','/dev/shm/avito190'))
SCHEDULE={'0':1,'1':1,'2':2,'3':3,'4':3,'gap':1,'test':5}
FEATURES=['n','found','maximum','average','equal','query','location','same_price','value','value_dev','value_pct',
          'logit','logit_dev','logit_pct','center','center_dev','center_pct','age','age_dev','age_pct']
ROW=np.dtype([('id','<u8'),('query','<u4'),('category','<u2'),('day','u1'),('length','u1'),('price','<f4'),
              ('click','<f4'),('relative','<f4'),('age','<f4'),('location','<u4'),('words','<u4',(12,))],align=True)
assert ROW.itemsize==88
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def raw(name,part='train'):
    return np.load(ROOT/f'cache/{name}_{part}.npy',mmap_mode='r')
def check_inputs(part):
    paths={'items':ROOT/f'v3/empirical/keys/items_{part}.npy','query':ROOT/f'nn_cache/{part}_query.npy',
           'tokens':TOKENS/f'{part}_title.npy',**{k:ROOT/f'cache/{k}_{part}.npy' for k in ('day','g','X')}}
    hashes={k:sha(p) for k,p in paths.items()}
    desc=json.loads((TOKENS/f'{part}.json').read_text())
    assert hashes['tokens']==desc['title'] and desc['input']['source']==sha(ROOT/'v190/tokens.py')
    return hashes,paths
def provenance():
    return {k:sha(ROOT/k) for k in ('v240/peers.cpp','v240/build.py','v190/tokens.py')}
def compile_engine():
    TEMP.mkdir(parents=True,exist_ok=True)
    lib=TEMP/f'peers_{os.getpid()}.so'
    env=dict(os.environ,TMPDIR=str(TEMP))
    subprocess.run(['g++','-std=c++17','-O3','-Wall','-Wextra','-ffp-contract=off','-fPIC','-shared',str(ROOT/'v240/peers.cpp'),'-o',str(lib)],env=env,check=True)
    engine=ct.CDLL(str(lib))
    lib.unlink()
    p=ct.c_void_p
    engine.encode.argtypes=[p,p,ct.c_uint];engine.encode.restype=None
    engine.run.argtypes=[p,ct.c_uint,ct.c_int,ct.c_int,p,ct.c_uint,p];engine.run.restype=ct.c_int
    return engine
def memory():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024
def assemble(part,engine,paths):
    day=raw('day',part)
    group=raw('g',part)
    data=np.zeros(len(group),dtype=ROW)
    data['day']=day
    for name,key in [('id','items'),('query','query')]:data[name]=np.load(paths[key],mmap_mode='r')
    assert np.all(data['query'][1:][group[1:]==group[:-1]]==data['query'][:-1][group[1:]==group[:-1]])
    left=0
    while left<len(data):
        stop=min(left+100000,len(data))
        if stop<len(data):stop+=np.searchsorted(group[stop:],group[stop],side='right')
        rows=data[left:stop]
        x=raw('X',part)[left:stop,:5].copy()
        rows['category']=x[:,3]
        rows['location']=x[:,4]
        rows['price']=np.where(np.isfinite(x[:,1]),x[:,1],0.)
        rows['age']=np.maximum(0.,np.nan_to_num(x[:,2],nan=0.))
        p=np.clip(np.nan_to_num(x[:,0].astype(float),nan=.01),.001,.999)
        s=np.log(p/(1-p))
        g=group[left:stop]
        starts=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
        sizes=np.diff(np.r_[starts,len(rows)])
        mean=np.repeat(np.add.reduceat(s,starts)/sizes,sizes)
        rows['click']=s;rows['relative']=s-mean
        tok=np.load(paths['tokens'],mmap_mode='r')[left:stop]
        assert tok.shape==(len(rows),14,3) and tok.dtype==np.int32 and tok.flags.c_contiguous
        engine.encode(rows.ctypes.data,tok.ctypes.data,len(rows))
        del tok
        left=stop
    print('assembled',part,len(data),'peak MiB',memory(),flush=True)
    return data
def folds(data):
    return ((data['query'].astype(np.uint32)*np.uint32(2654435761))>>31)
def generate(engine,train,target,key):
    h=SCHEDULE[key]
    result=np.zeros((len(target),len(FEATURES)),dtype=np.float32)
    assert train.dtype==target.dtype==ROW and train.flags.c_contiguous and target.flags.c_contiguous
    counts=[]
    if key=='0':
        assert np.all(target['day']==0)
        f=folds(target)
        assert not np.intersect1d(target['query'][f==0],target['query'][f==1]).size
        splits=[0,1]
    else:
        assert target['day'].min()>=h
        splits=[-1]
    for split in splits:
        count=engine.run(train.ctypes.data,len(train),h,split,target.ctypes.data,len(target),result.ctypes.data)
        counts.append(count)
    assert np.isfinite(result).all() and (result[:,0]<=24).all()
    assert np.all(result[result[:,0]==0]==0)
    assert np.all(result[:,0]<=result[:,1])
    return result.astype(np.float16),counts
def path(key):return CACHE/f'peers_{key}.npy'
def read(key):
    info=json.loads((OUT/f'{key}.json').read_text())
    assert info['source']==provenance() and info['sha']==sha(path(key))
    return np.load(path(key),mmap_mode='r')
def main(keys):
    CACHE.mkdir(exist_ok=True,parents=True,mode=0o700)
    OUT.mkdir(exist_ok=True,parents=True)
    engine=compile_engine()
    train_meta,train_paths=check_inputs('train')
    train=assemble('train',engine,train_paths)
    for key in keys:
        _,target_paths=(train_meta,train_paths) if key!='test' else check_inputs('test')
        target=assemble('test',engine,target_paths) if key=='test' else train[train['day']==int(4 if key=='gap' else key)]
        info=dict(name=key,rows=len(target),fields=FEATURES,source=provenance(),train=train_meta,target=_,
                  training_dates=list(range(SCHEDULE[key])),split='opposite raw query fold' if key=='0' else 'earlier dates only')
        meta=OUT/f'{key}.json'
        if meta.exists() and path(key).exists():
            rec=json.loads(meta.read_text())
            if all(rec.get(k)==v for k,v in info.items()) and rec['sha']==sha(path(key)):
                print('reused',key,flush=True)
                continue
        tic=time.perf_counter()
        values,counts=generate(engine,train,target,key)
        tmp=path(key).with_suffix('.part.npy')
        np.save(tmp,values)
        tmp.replace(path(key))
        info.update(sha=sha(path(key)),reference_listings=counts,
                    coverage={str(n):int((values[:,0]>=n).sum()) for n in [1,3,5,12,24]})
        meta.write_text(json.dumps(info,indent=2)+'\n')
        print('cache',key,counts,'support',info['coverage'],'seconds',round(time.perf_counter()-tic,1),'peak MiB',memory(),flush=True)
        del values,target
if __name__=='__main__':main(sys.argv[1:] or ['0','1','2','3','4','gap'])
