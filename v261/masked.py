"""Rescore changed slates using exact V260 snapshots and the reference history transform."""
from pathlib import Path
import json
from unittest.mock import patch
from v260.fit import CACHE,OUT as FIT,SEEDS,Blocks,Transfer,load,digest,torch,np,write
from v260.model import summarize
from v216.missing import make,Fragment
from v261.attend import OUT,zscore,vote
from v250.masked import CUTS,evaluate

DEST=OUT.parent/'rescore'


def rescore(d,sub,seed,h):
    key=f'detached_{seed}_h{h}'
    expected=DEST/f'{key}.json'
    if expected.exists():
        r=json.loads(expected.read_text())
        assert digest(Path(__file__))==r['code'] and digest(CACHE/f'cut_{key}.npz')==r['sha']
        return
    initial=json.loads((FIT/f'{key}.json').read_text())
    weights=CACHE/f'{key}.pt'
    assert initial['hashes'][weights.name]==digest(weights)
    net=Transfer('detached')
    net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    net.eval()
    extra={}
    base={}
    with torch.inference_mode():
        for (day,cut),obj in sub.items():
            if h==1 and day==3:continue
            groups=obj['groups']
            rows=obj['rows']
            m=Fragment(rows,obj['features'])
            scores=np.empty((len(rows),4),dtype=np.float32)
            with patch.object(d,'x',m):
                for g in d.batches(groups,4096):
                    batch,raw=d.batch(g)
                    ok=batch['ok'].numpy()
                    indices=np.searchsorted(rows,raw[ok])
                    scores[indices]=summarize(net(**batch)).numpy()[ok]
            assert np.isfinite(scores).all()
            extra[f'd{day}_{cut}']=scores
            if cut==24:
                ref=load(None,'detached',seed,day,h)
                ix=np.searchsorted(np.flatnonzero(np.repeat(d.day==day,d.sizes)),rows)
                sample=groups[:8]
                batch,raw=d.batch(sample)
                ok=batch['ok'].numpy()
                pos=np.searchsorted(rows,raw[ok])
                pred=summarize(net(**batch)).numpy()[ok]
                base[str(day)]=float(np.abs(pred-ref[ix[pos]]).max())
                np.testing.assert_allclose(pred,ref[ix[pos]],atol=1.e-5,rtol=3.e-6)
    dest=CACHE/f'cut_{key}.npz'
    np.savez(dest,**extra)
    write(expected,dict(code=digest(Path(__file__)),weights=digest(weights),sha=digest(dest),
                        base_max_error=base,counts={k:len(v) for k,v in extra.items()}))
    print('passed',key,flush=True)


def damaged(seed,h,day,cut):
    key=f'detached_{seed}_h{h}'
    file=CACHE/f'cut_{key}.npz'
    r=json.loads((DEST/f'{key}.json').read_text())
    assert digest(file)==r['sha'] and digest(Path(__file__))==r['code']
    with np.load(file) as full:return full[f'd{day}_{cut}']


def values(b,a,key,ix,small):
    day=int(b.d.name)
    h=1 if key=='gap' else 3
    full=np.stack([load(None,'detached',seed,day,h) for seed in SEEDS]).astype(float)
    out={}
    for cut in CUTS:
        t=full.copy()
        if cut:
            active=np.repeat(np.logical_or.reduceat((a[:,8]>0)&(a[:,10]<cut),b.starts),b.sizes)
            for i,seed in enumerate(SEEDS):
                t[i,active]=damaged(seed,h,day,cut)
        out[cut]=np.stack([.04*zscore(small,x) for x in t[:,ix,0]])
    return out


def factory(b,a,key,ix,small):
    f=values(b,a,key,ix,small)
    return lambda s,h:dict(votes=vote(small,s,f[h],2))


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d=Blocks('train')
    sub=make(d)
    for s in SEEDS:
        for h in [1,3]:rescore(d,sub,s,h)
    del d,sub
    evaluate(OUT,['votes'],factory)
