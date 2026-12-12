"""Replay the matching V225 input and verify the original V248 vector on every mask."""
import json
from v255.rebuild import OUT,NAMES,read,national,clusters,gates,recompute,shifts,devices,digest,np
from v233.base import OUT as PRIOR,CACHE
from v250.masked import CUTS,evaluate

def factory(b,a,key,ix,small):
    stamp=key if key=='gap' else key[1]
    normal=national(stamp)[ix]
    archive=read(stamp)[ix]
    group=clusters(stamp)[ix]
    path=CACHE/f'{key}_views.npy'
    assert digest(path)==json.loads((PRIOR/f'{key}_views.json').read_text())['sha256']
    mat=np.load(path,mmap_mode='r')
    assert mat.shape[1]==len(ix)
    sku=shifts(b,a,devices(b))['penalty'][ix]
    masks={}
    for cut in CUTS:
        v=a[ix,:11].copy()
        v[(v[:,8]>0)&(v[:,10]<cut),8]=0
        masks[cut]=gates(small,v,archive,normal,group)
    i=0
    def predict(base,cut):
        nonlocal i
        assert cut==(CUTS[(i-1)%len(CUTS)] if i else 0)
        values=recompute(small,mat[i],sku,base,*masks[cut])
        i+=1
        if i%20==0:print('checked',key,i,flush=True)
        return values
    return predict
if __name__=='__main__':evaluate(OUT,NAMES,factory)
