"""Chronological fitting, plus a separate strict three-day gap. Only selected batches see labels."""
from v203.data import Blocks,TEMP,ROOT,np,json,sha
from v203.model import Compass,loss,torch
import argparse,os,time
from pathlib import Path
CACHE=Path(os.environ.get('AVITO_SET_CACHE','/dev/shm/avito203'))
OUT=ROOT/'results_v203/learn'
EPOCHS=5
def tag(mode,seed,h):return f'{mode}_{seed}_d{h}'
def targets(h):return {1:[1,4],2:[2],3:[3,4],5:['test']}[h]
def metadata(mode,seed,h):
    return dict(mode=mode,seed=seed,until=h,epochs=EPOCHS,source={f:sha(ROOT/f) for f in ('v203/data.py','v203/model.py','v203/train.py','v190/tokens.py')})
def predict(d,idx,net):
    net.eval()
    out=np.full((len(d.group),4),np.nan,dtype='float32')
    with torch.inference_mode():
        for g in d.batches(idx,4096):
            feat,rows=d.batch(g)
            pred,own=net(**feat)
            keep=feat['ok'].numpy()
            out[rows[keep]]=torch.cat([pred,own[:,:,:1]],-1).numpy()[keep]
    return out
def load(mode,seed,h,t):
    key=tag(mode,seed,h)
    r=json.loads((OUT/f'{key}.json').read_text())
    assert r['params']==metadata(mode,seed,h)
    file=CACHE/f'{key}_{t}.npy'
    assert sha(file)==r['arrays'][str(t)]
    return np.load(file)
def run(d,mode,seed,h):
    key=tag(mode,seed,h)
    if (OUT/f'{key}.json').exists():
        for t in targets(h):load(mode,seed,h,t)
        print('reused',key,flush=True)
        return
    torch.manual_seed(seed+h)
    rng=np.random.default_rng(seed+h)
    net=Compass(d.x.shape[1],mode)
    optim=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.025)
    active=d.rows[(d.day<h)&d.positive]
    null=d.rows[(d.day<h)&~d.positive]
    trace=[]
    stats=dict(params=metadata(mode,seed,h),parameters=sum(p.numel() for p in net.parameters()),active=len(active),null=len(null),arrays={},trace=trace)
    print(key,stats,flush=True)
    for epoch in range(EPOCHS):
        tic=time.perf_counter()
        net.train()
        train=np.r_[active,rng.choice(null,size=len(null)//4,replace=False)]
        batches=d.batches(train,4096,rng)
        summary=[]
        for i,g in enumerate(batches):
            feat,rows=d.batch(g)
            pred,own=net(**feat)
            y=torch.from_numpy(d.y[rows]).float()
            total,parts=loss(pred,own,y,feat['ok'],mode)
            optim.zero_grad(set_to_none=True)
            total.backward()
            step=epoch+i/len(batches)
            optim.param_groups[0]['lr']=.0003+.0017*min(1.,.15+step*4,1.-max(0.,step-2.)/(EPOCHS-2))
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            optim.step()
            summary.append(parts.numpy())
        avg=np.mean(summary,axis=0)
        assert np.isfinite(avg).all()
        trace.append(dict(epoch=epoch+1,loss=avg.tolist(),strength=net.strength.detach().tolist()))
        print(key,epoch+1,'batches',len(batches),avg.round(4),'s',round(time.perf_counter()-tic,2),flush=True)
    data=d if h<5 else Blocks('test')
    for t in targets(h):
        idx=data.rows[data.day==t] if t!='test' else data.rows
        assert t=='test' or not np.intersect1d(idx,train).size
        ix=np.repeat(np.isin(data.rows,idx),data.sizes)
        raw=predict(data,idx,net)[ix]
        assert np.isfinite(raw).all()
        tmp=CACHE/f'{key}_{t}.npy'
        np.save(tmp,raw)
        stats['arrays'][str(t)]=sha(tmp)
        print('predicted',key,t,len(raw),raw.mean(0).round(3),flush=True)
    (OUT/f'{key}.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=['edge','local','plain'])
    cli.add_argument('seed',type=int)
    cli.add_argument('h',nargs='*',type=int)
    args=cli.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    CACHE.mkdir(exist_ok=True,mode=0o700,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    d=Blocks('train')
    for h in args.h or [1,2,3]:run(d,args.mode,args.seed,h)
