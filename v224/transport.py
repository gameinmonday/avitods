"""Rescore V222's fixed graph and seven networks from each of three training cutoffs."""
from v213.proxy import FOLDS,PARAMS,FEATURES,ptr,blocks,cache
from v219.prepare import function,KINDS,load
from v219.predict import adjustments
from v216.seed import fit,SEEDS,CACHE as OLD,OUT as TRAIN,raw,Blocks,torch,ROOT,np,pd,write,digest
from pathlib import Path
from unittest.mock import patch
import os,json,tempfile
OUT=ROOT/'results_v224'
CACHE=Path(os.environ.get('AVITO_TRANSPORT','/dev/shm/avito224'))
COMBOS=[*FOLDS,(1,4)]
def graphs():
    coef=pd.read_csv(PARAMS,float_precision='round_trip')
    assert list(coef.columns)==FEATURES+['intercept']
    beta=np.ascontiguousarray(coef.to_numpy(),float)
    fn=function()
    day=cache('day');data=cache('X')
    outputs={k:[] for k in COMBOS}
    for sl,dates,g,args in blocks():
        for h in (1,2,3):
            active=[(k,d) for k,d in COMBOS if k==h and d in dates]
            if not active:continue
            use=np.full(len(g),h+1,dtype=np.int32)
            x=np.zeros((sl.stop-sl.start,len(KINDS)),np.uint16)
            assert fn(*args,ptr(use),ptr(beta),ptr(x))==0
            values=np.stack(adjustments(x,data[sl]),1)
            for k,d in active:
                ix=day[sl]==d
                outputs[k,d].append(values[ix])
                if (k,d)==(3,4):np.testing.assert_array_equal(x[ix],load('train')[sl][ix])
    info={}
    for (h,d),parts in outputs.items():
        dest=CACHE/f'graph_{h}_{d}.npy'
        v=np.concatenate(parts)
        if (h,d)==(1,4):np.testing.assert_array_equal(v,np.stack(adjustments(load('gap'),data[day==4]),1))
        np.save(dest,v)
        info[f'{h}_{d}']=dict(sha=digest(dest),active=(v!=0).sum(axis=0).tolist())
    write(OUT/'graph.json',dict(inputs=digest(PARAMS),scores=info))
    print('graph verified',flush=True)
def score(seed,h,day):
    if (h,day) in [(1,4),(3,4)]:return raw(None,seed,day,h)
    f=CACHE/f'{seed}_{h}_{day}.npy'
    ref=json.loads((OUT/'net'/f'{seed}_{h}.json').read_text())
    assert digest(f)==ref['scores'][str(day)]
    return np.load(f)
def network(data,seed,h):
    log=OUT/'net'/f'{seed}_{h}.json'
    if log.exists():
        for d in ([2,3] if h==1 else [3,4]):score(seed,h,d)
        return
    index={1:1,2:2}[h]
    days=([1,2,3] if h==1 else [2,3,4])
    meta=dict(seed=seed,h=h,scores={},source=digest(Path(__file__)))
    def save(day,s):
        if day==index:
            np.testing.assert_array_equal(s,raw(data,seed,day,h))
            meta['matched_prior_day']=day
            return
        f=CACHE/f'{seed}_{h}_{day}.npy'
        np.save(f,s)
        meta['scores'][str(day)]=digest(f)
    if h==1:
        model=fit.Compass(data.x.shape[1],'edge')
        prior=OLD/f'{seed}_1.pt'
        assert digest(prior)==json.loads((TRAIN/f'{seed}_1.json').read_text())['weights']
        model.load_state_dict(torch.load(prior,map_location='cpu',weights_only=True))
        for d in days:
            out=fit.predict(data,data.rows[data.day==d],model)[:,0]
            save(d,out[np.repeat(data.day==d,data.sizes)])
    else:
        with tempfile.TemporaryDirectory(dir=CACHE) as temp:
            path=Path(temp)
            with patch.object(fit,'CACHE',path),patch.object(fit,'OUT',path),patch.object(fit,'targets',lambda epoch:days):
                fit.run(data,'edge',seed,h)
            name=fit.tag('edge',seed,h)
            for d in days:save(d,np.load(path/f'{name}_{d}.npy')[:,0].copy())
    write(log,meta)
    print('verified',seed,h,flush=True)
if __name__=='__main__':
    CACHE.mkdir(exist_ok=True,parents=True,mode=0o700)
    OUT.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not (OUT/'graph.json').exists():graphs()
    data=Blocks('train')
    for h in [1,2]:
        for s in SEEDS:network(data,s,h)
