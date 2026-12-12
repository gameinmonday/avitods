"""Fit the 216-parameter past-view retrieval model with no target or OOF score arrays."""
import json
from types import SimpleNamespace as NS
from v168.recover import ROOT,WORDS,Match,fit,pairs,examples,digest,write,np,torch
from v31.intent import encode_raw
STAGE=ROOT/'results_v168/learn'
def block(day):
    def arr(k):return np.load(ROOT/f'cache/{k}_train.npy',mmap_mode='r')
    rows=np.flatnonzero(arr('day')==day)
    g=arr('g')[rows]
    starts=np.r_[0,1+np.flatnonzero(g[1:]!=g[:-1])]
    b=NS(d=NS(name=str(day),rows=rows),starts=starts,sizes=np.diff(np.r_[starts,len(g)]))
    return b,arr('X')[rows]
def from_dict(state):
    model=Match()
    model.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in state.items()})
    return model.eval()
def train():
    torch.set_num_threads(1)
    if not (WORDS/'train_modifiers.npy').is_file():encode_raw('train')
    samples=[];stats={}
    for day in range(5):
        b,a=block(day)
        data=pairs(b,a)
        sample=examples(data)
        stats[str(day)]=dict(slates=int(np.unique(data.slate[data.total>1]).size),anchors=len(sample[0]))
        samples.append(sample)
    net=fit(samples,False)
    state={k:v.tolist() for k,v in net.state_dict().items()}
    assert sum(x.numel() for x in net.parameters())==216
    assert sum(x.numel() for x in net.pair.parameters())==128
    path=STAGE/'weights.json'
    write(path,state)
    loaded=from_dict(json.loads(path.read_text()))
    for name,w in net.state_dict().items():assert torch.equal(w,loaded.state_dict()[name])
    sample=torch.tensor(samples[-1][0][:64])
    torch.testing.assert_close(net(sample),loaded(sample),rtol=0.,atol=0.)
    write(STAGE/'training.json',dict(data=stats,version=torch.__version__,parameters=216,pair_parameters=128,
        sources={k:digest(ROOT/k) for k in ['v168/recover.py','v168/train.py','v31/intent.py']},weight_sha256=digest(path),
        input_sha256={p.name:digest(p) for p in [WORDS/'train_modifiers.npy',*[ROOT/f'cache/{x}_train.npy' for x in ['day','g','X']]]}))
    print(stats,digest(path))
if __name__=='__main__':train()
