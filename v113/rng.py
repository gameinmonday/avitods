"""Check pre-optimizer RNG and initial weights inside all five training functions."""
from contextlib import ExitStack
from hashlib import sha256
import numpy as np
from v113.train import release,net,WIDTH,restore_stream,SimpleNamespace,patch,OUT,torch
from v85 import train as base
from v108 import train as signals
from v19.bench import write

def capture(version):
    class StopBeforeOptimizer(Exception):pass
    values={}
    def snapshot(parameters,**kwargs):
        values['parameters']=sha256(b''.join(p.detach().numpy().tobytes() for p in parameters)).hexdigest()
        values['rng']=sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
        masks=[torch.nn.functional.dropout(torch.ones(4096,n),p).numpy().tobytes()
               for n,p in [(30,.10),(60,.12),(40,.10)]]
        values['dropout']=[sha256(mask).hexdigest() for mask in masks]
        raise StopBeforeOptimizer()
    width=WIDTH+(18 if version>=108 else 0)
    data=SimpleNamespace(group=np.zeros(3,dtype=int),names=['']*width,y=np.array([1,3,0]))
    with ExitStack() as stack:
        stack.enter_context(patch.object(torch.optim,'AdamW',snapshot))
        if version in (109,113):stack.enter_context(patch.object(net,'SlateNet',release.expanded))
        if version==113:stack.enter_context(patch.object(net,'tiny',SimpleNamespace(TinyRanker=restore_stream)))
        try:{85:base,108:signals}.get(version,net).fit(data,np.ones(3,dtype=bool))
        except StopBeforeOptimizer:return values
    raise AssertionError('optimizer was not intercepted')
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    checks={v:capture(v) for v in (85,107,108,109,113)}
    for key in ['rng','dropout']:
        assert all(checks[v][key]==checks[85][key] for v in [107,108,113])
        assert checks[109][key]!=checks[85][key]
    assert checks[109]['parameters']==checks[113]['parameters']
    write(OUT/'rng.json',checks)
    for version,z in checks.items():
        print(version,z['rng'][:12],z['dropout'][0][:12],z['parameters'][:12])
