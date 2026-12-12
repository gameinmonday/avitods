"""Chronological V203 replication with seven fixed seeds and D0 text-disjoint cross-fitting."""
from v203 import train as fit
from v203.data import Blocks,TEMP
from v203.blend import SEEDS as ORIGINAL
from v186.context import digest,ROOT,np,write,pd
from pathlib import Path
from unittest.mock import patch
from zlib import crc32
import json,torch,os,tempfile,sys
OUT=ROOT/'results_v216/learn'
CACHE=Path(os.environ.get('AVITO_SEED_CACHE','/dev/shm/avito216'))
SEEDS=ORIGINAL+[216101,216102,216103,216104]
def split(d):
    # The query representation includes at most eight words. Identical encoded
    # queries and repeated queries always land in the same half.
    folds=np.full(len(d.rows),-1,dtype='int32')
    ix=d.rows[d.day==0]
    folds[ix]=np.array([crc32(d.query[q].tobytes())%2 for q in ix])
    assert np.bincount(folds[ix]).min()>.4*len(ix)
    return folds
def run(d,seed,tag,part=None):
    key=f'{seed}_{tag}'
    meta=OUT/f'{key}.json'
    if meta.exists():
        info=json.loads(meta.read_text())
        assert info['source']==digest(Path(__file__))
        for k,r in info['predictions'].items():assert digest(CACHE/f'{key}_{k}.npy')==r
        if 'weights' in info:assert digest(CACHE/f'{key}.pt')==info['weights']
        return
    restore=fit.predict
    h=1 if part is not None else int(tag)
    original=d.day
    if part is not None:
        folds=split(d)
        # Reuse the chronological trainer with pseudo-days for D0 cross-fitting.
        d.day=np.where(folds<0,8,(folds==part).astype('int32'))
    intended=[1] if part is not None else fit.targets(h)
    path=CACHE/f'{key}.pt'
    def predict(data,idx,net):
        if not path.exists():torch.save(net.state_dict(),path)
        return restore(data,idx,net)
    if path.exists():path.unlink()
    info=dict(tag=tag,seed=seed,source=digest(Path(__file__)),part=part,predictions={})
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        folder=Path(tmp)
        with patch.object(fit,'CACHE',folder),patch.object(fit,'OUT',folder),patch.object(fit,'predict',predict),patch.object(fit,'targets',lambda epoch:intended):
            fit.run(d,'edge',seed,h)
        name=fit.tag('edge',seed,h)
        rec=json.loads((folder/f'{name}.json').read_text())
        info['training']=rec
        if part is not None:
            info['rows']=int(np.sum(d.sizes[d.day==1]))
            info['fold_queries']=int((d.day==1).sum())
        if h in (1,3,5) and part is None:info['weights']=digest(path)
        else:path.unlink()
        for day in intended:
            src=folder/f'{name}_{day}.npy'
            if seed in ORIGINAL and part is None and h!=5:
                assert rec['arrays'][str(day)]==digest(fit.CACHE/src.name)
            p=CACHE/f'{key}_{day}.npy'
            np.save(p,np.load(src)[:,0].copy())
            info['predictions'][str(day)]=digest(p)
    d.day=original
    write(meta,info)
    print('done',key,flush=True)
def load(seed,tag,day):
    k=f'{seed}_{tag}'
    path=CACHE/f'{k}_{day}.npy'
    meta=json.loads((OUT/f'{k}.json').read_text())
    assert digest(path)==meta['predictions'][str(day)]
    return np.load(path)
def raw(d,seed,day,h):
    if day==0:
        cross=split(d)
        folds=np.repeat(cross[d.day==0],d.sizes[d.day==0])
        x=np.empty(len(folds),dtype='float32')
        for part in (0,1):x[folds==part]=load(seed,'fold'+str(part),1)
        return x
    if seed in ORIGINAL and h==2:return fit.load('edge',seed,2,2)[:,0]
    return load(seed,str(h),day)
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    CACHE.mkdir(exist_ok=True,parents=True,mode=0o700)
    OUT.mkdir(exist_ok=True,parents=True)
    data=Blocks('train')
    if 'test' in sys.argv:
        for seed in SEEDS:run(data,seed,'5')
    else:
        for seed in SEEDS:
            for part in (0,1):run(data,seed,'fold'+str(part),part)
            for h in ([1,3] if seed in ORIGINAL else [1,2,3]):run(data,seed,str(h))
