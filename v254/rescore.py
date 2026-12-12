"""Refit exact V253 models for masked inference. Refuse non-identical unmasked predictions."""
from pathlib import Path
import tempfile,json,sys
from unittest.mock import patch
from v253 import fit as a
from v216.missing import make,Fragment
from v253.fit import fit,Calibrated,SEEDS,CACHE,ROOT,torch,np,digest,write
OUT=ROOT/'results_v254/rescore'


def replay(d,sub,seed,h):
    key=f'augment_{seed}_h{h}'
    expected=OUT/f'{key}.json'
    if expected.exists():
        r=json.loads(expected.read_text())
        assert digest(Path(__file__))==r['code'] and digest(CACHE/f'cut_{key}.npz')==r['sha']
        return
    initial=json.loads((a.OUT/f'{key}.json').read_text())
    reference=fit.predict
    kept=[]
    def capture(data,idx,net):
        if not kept:kept.append(net)
        return reference(data,idx,net)
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        tmp=Path(tmp)
        with patch.object(a,'CACHE',tmp),patch.object(a,'OUT',tmp),patch.object(fit,'predict',capture):
            a.run(d,'augment',seed,f'h{h}')
        results=json.loads((tmp/f'{key}.json').read_text())
        assert results==initial
        for f,sha in initial['hashes'].items():
            assert digest(tmp/f)==digest(CACHE/f)==sha
    net=kept[0]
    net.eval()
    weights=CACHE/f'{key}.pt'
    torch.save(net.state_dict(),weights)
    extra={}
    for (day,cut),obj in sub.items():
        if h==1 and day==3:continue
        g=obj['groups']
        m=Fragment(obj['rows'],obj['features'])
        with patch.object(d,'x',m):
            scores=[]
            for rate in [1.,0.]:
                d.rate=rate
                scores.append(reference(d,g,net)[obj['rows'],0])
        block=np.column_stack(scores)
        assert np.isfinite(block).all()
        extra[f'd{day}_{cut}']=block
    dest=CACHE/f'cut_{key}.npz'
    np.savez(dest,**extra)
    write(expected,dict(code=digest(Path(__file__)),weights=digest(weights),sha=digest(dest),
                        forecasts=initial['hashes'],counts={k:len(v) for k,v in extra.items()}))
    print('replay passed',key,flush=True)


def load(seed,h,day,cut):
    key=f'augment_{seed}_h{h}'
    file=CACHE/f'cut_{key}.npz'
    r=json.loads((OUT/f'{key}.json').read_text())
    assert digest(file)==r['sha'] and digest(Path(__file__))==r['code']
    with np.load(file) as full:return full[f'd{day}_{cut}']


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d=Calibrated('train')
    sub=make(d)
    for s in SEEDS:
        for h in [1,3]:replay(d,sub,s,h)
