"""Ephemeral title codes for the V187 audit, unique within slates only."""
from v187.units import encode,np,ROOT
from v186.context import digest,write
import json
CACHE=ROOT/'results_v197/.scratch'
def codes(part='train'):
    x=CACHE/f'{part}.npy';meta=x.with_suffix('.json')
    src={p:digest(ROOT/p) for p in ['v187/units.py',f'cache/g_{part}.npy',f'cache/day_{part}.npy']}
    if not (x.is_file() and meta.is_file() and json.loads(meta.read_text())==dict(inputs=src,sha=digest(x))):
        CACHE.mkdir(parents=True,exist_ok=True)
        days=np.unique(np.load(ROOT/f'cache/day_{part}.npy'))
        xx=encode(days,part)
        np.save(x,xx)
        write(meta,dict(inputs=src,sha=digest(x)))
    return np.load(x,mmap_mode='r')
if __name__=='__main__':
    for part in ['train','test']:
        print(part,codes(part).shape,flush=True)
