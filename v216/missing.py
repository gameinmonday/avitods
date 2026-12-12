"""Recompute all item-history inputs for the affected slates and rescore after censoring."""
from pathlib import Path
from unittest.mock import patch
import tempfile,torch,sys,json
from v203 import data,train
from v216.seed import SEEDS,CACHE,OUT,Blocks,np,digest,write
from v200.evaluate import CUTS
FOLDER=OUT.parent/'rescore'
class Fragment:
    def __init__(self,index,compact):
        self.index=index
        self.compact=compact
    def __getitem__(self,rows):
        local=np.searchsorted(self.index,rows)
        assert np.all(self.index[local]==rows)
        return self.compact[local]
def encode(a,t,s):
    with tempfile.TemporaryDirectory(dir=CACHE) as temp:
        with patch.object(data,'fields',lambda part:(a,t,s)),patch.object(data,'TEMP',Path(temp)),patch.object(data,'FOLDER',Path(temp)),patch.object(data,'build',lambda _part:None):
            data.prepare('fragment')
            return np.load(Path(temp)/'local_fragment.npy')
def make(d):
    x,t,s=data.fields('train')
    sub={}
    for day in [3,4]:
        for cut in CUTS[1:]:
            mask=(x[:,8]>0)&(x[:,10]<cut)
            chosen=(d.day==day)&np.logical_or.reduceat(mask,d.starts)
            groups=np.flatnonzero(chosen)
            rows=np.flatnonzero(np.repeat(chosen,d.sizes))
            assert len(groups)>0
            a=x[rows].copy()
            starts=np.r_[0,np.flatnonzero(np.diff(d.group[rows]))+1]
            sizes=d.sizes[groups]
            remove=mask[rows]
            if cut==CUTS[1]:np.testing.assert_array_equal(encode(a,t[rows],s[rows]),d.x[rows])
            a[remove,8]=0.
            a[remove,10]=np.nan
            a[remove,45:47]=0.
            a[remove,47]=np.nan
            a[:,48]=np.repeat(np.add.reduceat((a[:,8]>0).astype(float),starts)/sizes,sizes)
            sub[day,cut]=dict(groups=groups,rows=rows,features=encode(a,t[rows],s[rows]))
    return sub
def rescore(d,sub,seed,h):
    key=f'{seed}_{h}'
    expected=FOLDER/f'{key}.json'
    if expected.exists():
        info=json.loads(expected.read_text())
        assert digest(Path(__file__))==info['source'] and digest(CACHE/f'cut_{key}.npz')==info['sha']
        return
    checkpoint=CACHE/f'{key}.pt'
    old=json.loads((OUT/f'{key}.json').read_text())
    assert digest(checkpoint)==old['weights']
    model=train.Compass(d.x.shape[1],'edge')
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    model.eval()
    extra={}
    for (day,cut),obj in sub.items():
        if h==1 and day==3:continue
        g=obj['groups']
        m=Fragment(obj['rows'],obj['features'])
        with patch.object(d,'x',m):
            scores=train.predict(d,g,model)[:,0]
        block=scores[obj['rows']]
        assert np.isfinite(block).all()
        extra[f'd{day}_{cut}']=block
    dest=CACHE/f'cut_{key}.npz'
    np.savez(dest,**extra)
    write(expected,dict(source=digest(Path(__file__)),weights=old['weights'],sha=digest(dest),counts={k:len(v) for k,v in extra.items()}))
    print('done',key,flush=True)
def load(seed,h,day,cut):
    key=f'{seed}_{h}'
    file=CACHE/f'cut_{key}.npz'
    info=json.loads((FOLDER/f'{key}.json').read_text())
    assert digest(file)==info['sha'] and digest(Path(__file__))==info['source']
    with np.load(file) as full:return full[f'd{day}_{cut}']
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d=Blocks('train')
    sub=make(d)
    for s in SEEDS:
        for h in [1,3]:
            if (OUT/f'{s}_{h}.json').is_file():rescore(d,sub,s,h)
