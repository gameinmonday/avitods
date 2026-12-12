"""Re-estimate V240 quartiles on four half-samples, grouped by historical item ID."""
from pathlib import Path
import os,json,sys,time
import numpy as np
from v240.build import (ROOT,compile_engine,assemble,generate,sha,check_inputs,memory,
                        SCHEDULE,provenance,read as full)
OUT=ROOT/'results_v242/peers'
CACHE=Path(os.environ.get('AVITO_242','/dev/shm/avito242'))
# Two partitions. Within each one entire historical listing trajectories are disjoint.
# The same code applies to all dates, including D0 opposite-query folds.
SPLITS=[(63,0),(63,1),(62,0),(62,1)]

def compact(x):
    y=np.zeros((len(x),3),np.uint8)
    y[:,0]=x[:,0]
    for j,k in enumerate([10,16],start=1):
        den=y[:,0]*2
        y[:,j]=np.rint(x[:,k].astype(float)*den)
        assert np.all(y[:,j]<=den)
        np.testing.assert_array_equal(x[:,k],(y[:,j].astype(float)/np.maximum(den,1)).astype(np.float16))
    return y

def one(engine,train,target,key):
    t=time.perf_counter()
    x=np.zeros((len(target),len(SPLITS),3),np.uint8)
    counts=[]
    historical=train['day']<SCHEDULE[key]
    for i,(bit,value) in enumerate(SPLITS):
        mask=historical&(((train['id']>>bit)&1)==value)
        a=train[mask]
        features,used=generate(engine,a,target,key)
        x[:,i]=compact(features)
        counts.append(used)
        print('partition',key,i,used,round(time.perf_counter()-t,1),'sec peak MiB',memory(),flush=True)
        del a,features
    return x,counts

def path(key):return CACHE/f'halves_{key}.npy'
def recipe():return dict(provenance(),**{'v242/views.py':sha(ROOT/'v242/views.py')})
def read(key):
    m=json.loads((OUT/f'{key}.json').read_text())
    assert m['source']==recipe() and sha(path(key))==m['sha']
    return np.load(path(key),mmap_mode='r')

def main(keys):
    CACHE.mkdir(exist_ok=True,mode=0o700,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    engine=compile_engine()
    train_meta,paths=check_inputs('train')
    train=assemble('train',engine,paths)
    for key in keys:
        src,test=check_inputs('test') if key=='test' else (train_meta,paths)
        target=assemble('test',engine,test) if key=='test' else train[train['day']==int(4 if key=='gap' else key)]
        info=dict(key=key,rows=len(target),hash_bits=[list(k) for k in SPLITS],
                  source=recipe(),training=train_meta,target=src)
        receipt=OUT/f'{key}.json'
        if receipt.is_file() and path(key).is_file():
            rec=json.loads(receipt.read_text())
            if all(rec.get(k)==v for k,v in info.items()) and rec['sha']==sha(path(key)):continue
        views,counts=one(engine,train,target,key)
        total=json.loads((ROOT/f'results_v240/peers/{key}.json').read_text())['reference_listings']
        for left,right in [(0,1),(2,3)]:np.testing.assert_array_equal(np.add(counts[left],counts[right]),total)
        tmp=path(key).with_suffix('.part.npy')
        np.save(tmp,views)
        tmp.replace(path(key))
        f=compact(full(key))
        assert len(views)==len(f)
        info.update(sha=sha(path(key)),n=counts,available=(views[:,:,0]>=5).sum(axis=0).tolist())
        receipt.write_text(json.dumps(info,indent=2)+'\n')
        del views,target
if __name__=='__main__':main(sys.argv[1:] or ['0','1','2','3','4','gap'])
