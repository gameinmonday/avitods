"""Chronological V203 replication with label-free day-specific pCTR normalization."""
from pathlib import Path
from unittest.mock import patch
import tempfile,sys,json,os
import torch
import numpy as np
from v216.seed import fit,split,Blocks,ORIGINAL as SEEDS,ROOT,digest,write
from v252.warp import read,COLS
from v243.fit import parts

OUT=ROOT/'results_v253/fit'
CACHE=Path(os.environ.get('AVITO_253','/dev/shm/avito253'))
TAGS=['a','b','h1','h2','h3']


class Calibrated(Blocks):
    def __init__(self,part):
        super().__init__(part)
        self.alternate=read(part)
        self.rate=1.
        self.rng=None

    def batch(self,group):
        x,rows=super().batch(group)
        if self.rate:
            p=torch.from_numpy(self.alternate[rows]).float()/32.
            if self.rate<1:
                yes=self.rng.random(len(group))<self.rate
                p[~yes]=x['x'][~yes][:,:,COLS]
            x['x'][:,:,COLS]=p
        return x,rows


def run(d,mode,seed,tag):
    name=f'{mode}_{seed}_{tag}'
    meta=OUT/f'{name}.json'
    spec=dict(mode=mode,seed=seed,tag=tag,source={p:digest(ROOT/p) for p in [
        'v203/model.py','v203/data.py','v203/train.py','v216/seed.py','v243/fit.py',
        'v252/warp.py','v253/fit.py']})
    if meta.exists():
        r=json.loads(meta.read_text())
        assert r['params']==spec
        if all((CACHE/f).exists() and digest(CACHE/f)==h for f,h in r['hashes'].items()):
            print('reused',name,flush=True)
            return
    original=d.day
    train,tests=parts(d,tag)
    h=int(tag[1:]) if tag.startswith('h') else 1
    if tag in ['a','b']:
        d.day=np.where(train,0,np.where(tests[0],1,8))
    assert np.array_equal(train,d.day<h)
    assert mode in ('uniform','augment','control')
    d.rate={'augment':.5,'uniform':1.,'control':0.}[mode]
    d.rng=np.random.default_rng(seed+h)
    reference=fit.predict
    hashes={}
    def store(path):
        hashes[path.name]=digest(path)
    def prediction(data,idx,net):
        destination='test' if h==5 else int(original[idx[0]])
        if h<5:
            assert np.array_equal(idx,np.flatnonzero(tests[destination]))
        else:
            weights=CACHE/f'{name}.pt'
            torch.save(net.state_dict(),weights)
            store(weights)
        ix=np.repeat(np.isin(data.rows,idx),data.sizes)
        both=[]
        for rate in [1.,0.]:
            data.rate=rate
            output=reference(data,idx,net)
            both.append(output[ix,0])
        fn=CACHE/f'{name}_{destination}.npy'
        np.save(fn,np.column_stack(both))
        store(fn)
        return output
    targets=(lambda v:[1]) if tag in ['a','b'] else fit.targets
    try:
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            p=Path(tmp)
            with patch.object(fit,'CACHE',p),patch.object(fit,'OUT',p),patch.object(fit,'Blocks',Calibrated), \
                 patch.object(fit,'predict',prediction),patch.object(fit,'targets',targets):
                fit.run(d,'edge',seed,h)
            r=json.loads((p/(fit.tag('edge',seed,h)+'.json')).read_text())
            write(meta,dict(params=spec,training=r,hashes=hashes))
    finally:
        d.day=original
    print('done',name,flush=True)


def load(d,mode,seed,day,h):
    def file(tag):
        key=f'{mode}_{seed}_{tag}'
        r=json.loads((OUT/f'{key}.json').read_text())
        x=CACHE/f'{key}_{day}.npy'
        assert digest(x)==r['hashes'][x.name]
        return np.load(x)
    if h==0:
        codes=split(d)
        mask=d.day==0
        fold=np.repeat(codes[mask],d.sizes[mask])
        y=np.empty((len(fold),2),np.float32)
        for k,t in enumerate(['a','b']):
            y[fold==k]=file(t)
        return y
    return file(f'h{h}')


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    CACHE.mkdir(exist_ok=True,mode=0o700,parents=True)
    d=Calibrated('train')
    for seed in map(int,sys.argv[2].split(',')):
        for t in sys.argv[3:] or TAGS:
            run(d,sys.argv[1],seed,t)
