"""Refit-free transport of historical proxy parameters to new scoring dates."""
from v213.embargo import CACHE,OUT,ROOT,write,digest,FOLDS
from v204.fit import np,pd,cache,BANDS,BASIS,FEATURES,ptr,build,blocks
from v204.rules import plans,masks
from v204.early import validate,proxy
from v186.context import dataset
import json
PARAMS=ROOT/'results_v204/coefs.csv'
FOLDER=OUT.parent/'proxy'
def run():
    CACHE.mkdir(exist_ok=True,mode=0o700,parents=True)
    coef=pd.read_csv(PARAMS,float_precision='round_trip')
    assert list(coef.columns)==FEATURES+['intercept']
    beta=np.ascontiguousarray(coef.to_numpy(),dtype=np.float64)
    assert beta.shape==(5,49)
    f=build()
    day=cache('day');x=cache('X')
    validate()
    selected=[*FOLDS,(1,4)]
    outputs={(h,d):[] for h,d in selected}
    for sl,dates,g,args in blocks():
        for h in (1,2,3):
            active=[(k,d) for k,d in selected if k==h and d in dates]
            if not active:continue
            use=np.full(len(g),h+1,dtype=np.int32)
            values=np.zeros((sl.stop-sl.start,len(BANDS),len(BASIS)),np.uint8)
            assert f(*args,ptr(use),ptr(beta),ptr(values),0,None,None)==0
            offsets=plans(masks(values),x[sl,8]==0)['directed']
            for k,d in active:
                outputs[k,d].append(offsets[day[sl]==d])
    stats={}
    for (h,d),rows in outputs.items():
        key=f'{h}_{d}'
        shifts=np.concatenate(rows)
        if (h,d) in ((1,4),(3,4)):
            b,a,_=dataset(4)
            expected=plans(masks(proxy(b,h==1)),a[:,8]==0)['directed']
            np.testing.assert_array_equal(shifts,expected)
        dest=CACHE/f'shift_{key}.npy'
        np.save(dest,shifts)
        stats[key]=dict(train_end=h-1,day=d,count=len(shifts),changed=int((shifts!=0).sum()),sha=digest(dest))
    write(FOLDER/'scores.json',dict(coefs=digest(PARAMS),scores=stats))
    print('verified two original predictions',stats.keys(),flush=True)
def get(h,day):
    k=f'{h}_{day}'
    meta=json.loads((FOLDER/'scores.json').read_text())
    path=CACHE/f'shift_{k}.npy'
    assert meta['coefs']==digest(PARAMS) and digest(path)==meta['scores'][k]['sha']
    return np.load(path)
if __name__=='__main__':run()
