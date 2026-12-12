"""Different price distributions for each item type within a search location."""
from pathlib import Path
import json,os,sys,time
import numpy as np
from v240.build import (ROOT,FEATURES,compile_engine,assemble,generate,sha,memory,
                        check_inputs,provenance,SCHEDULE)
OUT=ROOT/'results_v255/market'
CACHE=Path(os.environ.get('AVITO_255','/dev/shm/avito255'))
FIELDS=('n','maximum','average','equal','query','value','value_dev','value_pct','center_pct')
COLUMNS=[FEATURES.index(k) for k in FIELDS]

def unit(rows):
    return (rows['category'].astype(np.uint64)<<32)|rows['location'].astype(np.uint64)

def localize(archive,target):
    # A historical listing can be offered in multiple markets. Distinct snapshots
    # are kept for each (item, search location). The same listing in another
    # market is still ineligible because the category-market pair must match.
    keys,inverse=np.unique(unit(archive),return_inverse=True)
    assert len(keys)<65535
    query=unit(target)
    where=np.searchsorted(keys,query)
    missing=(where==len(keys))|(keys[np.minimum(where,len(keys)-1)]!=query)
    where[missing]=65535
    archive['category']=inverse
    target['category']=where
    for data in [archive,target]:
        data['id']^=data['location'].astype(np.uint64)*np.uint64(0x9e3779b97f4a7c15)
    return missing,len(keys)

def estimate(engine,train,target,key):
    # mutate only these new slices
    archive=train[train['day']<SCHEDULE[key]]
    sample=target.copy()
    missing,n=localize(archive,sample)
    x,counts=generate(engine,archive,sample,key)
    assert not x[missing].any()
    assert (x[x[:,0]>=1,6]==1.).all()
    result=np.ascontiguousarray(x[:,COLUMNS])
    rec=dict(markets=n,unseen_market=int(missing.sum()),reference=counts,
       coverage={str(k):int((result[:,0]>=k).sum()) for k in [1,3,5,12,24]})
    return result,rec

def recipe():return dict(provenance(),**{'v255/market.py':sha(ROOT/'v255/market.py')})
def path(key):return CACHE/f'market_{key}.npy'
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
        info=dict(key=key,rows=len(target),fields=list(FIELDS),source=recipe(),training=train_meta,target=src)
        receipt=OUT/f'{key}.json'
        if receipt.is_file() and path(key).is_file():
            rec=json.loads(receipt.read_text())
            if all(rec.get(k)==v for k,v in info.items()) and rec['sha']==sha(path(key)):continue
        start=time.perf_counter()
        x,stats=estimate(engine,train,target,key)
        tmp=path(key).with_suffix('.part.npy')
        np.save(tmp,x)
        tmp.replace(path(key))
        info.update(sha=sha(path(key)),**stats)
        receipt.write_text(json.dumps(info,indent=2)+'\n')
        print(key,stats,round(time.perf_counter()-start,1),'sec peak MiB',memory(),flush=True)
        del x,target
if __name__=='__main__':main(sys.argv[1:] or ['0','1','2','3','4','gap'])
