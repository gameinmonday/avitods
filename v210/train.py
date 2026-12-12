"""Chronological duel training, averaging three epochs before inference."""
from v210.records import Records,np,ROOT,Path,digest,write
from v210.graph import Duel,criterion,torch
import time,os,json,sys
OUT=ROOT/'results_v210/learn'
CACHE=Path(os.environ.get('AVITO_DUEL_CACHE','/dev/shm/avito210'))
MODES=['duel','local','message']
SEEDS=[210101,210102,210103]
TGT={1:[1,4],2:[2],3:[3,4]}
def spec(mode,h,seed):
    return dict(mode=mode,h=h,seed=seed,epochs=5,avg=[3,4,5],inputs={f:digest(ROOT/f) for f in ['v210/train.py','v210/graph.py','v210/records.py','v203/data.py']})
def path(mode,h,seed):
    return f'{mode}_d{h}_{seed}'
def predict(d,v,g,mode):
    val=np.full((len(d.group),4),np.nan,dtype='float32')
    v.eval()
    with torch.inference_mode():
        for group in d.batches(g,4096):
            info,rows=d.prepare(group,mode)
            z,pred=v(**info)
            keep=info['ok'].numpy()
            total=((z-pred[:,:,0])*info['ok']).sum(1)
            assert total.abs().max().item()<1.e-4
            val[rows[keep]]=torch.cat([z[:,:,None],pred],dim=2).numpy()[keep]
    out=val[np.repeat(np.isin(d.rows,g),d.sizes)]
    assert np.isfinite(out).all()
    return out
def get(mode,h,seed,day):
    k=path(mode,h,seed)
    t=json.loads((OUT/f'{k}.json').read_text())
    assert t['params']==spec(mode,h,seed)
    p=CACHE/f'{k}_{day}.npy'
    assert t['predictions'][str(day)]==digest(p)
    return np.load(p)
def run(d,mode,h,seed):
    k=path(mode,h,seed)
    file=OUT/f'{k}.json'
    if file.exists():
        for day in TGT[h]:get(mode,h,seed,day)
        return
    torch.manual_seed(seed+h);rng=np.random.default_rng(seed+h)
    d.norm(h)
    net=Duel(len(d.avg),mode)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.08)
    active=d.rows[(d.day<h)&d.positive]
    null=d.rows[(d.day<h)&~d.positive]
    cfg=spec(mode,h,seed)
    stats=dict(params=cfg,active=len(active),null=len(null),parameters=sum(p.numel() for p in net.parameters()),trace=[],predictions={})
    print(k,'active',len(active),'parameters',stats['parameters'],flush=True)
    snapshots=[]
    for epoch in range(1,cfg['epochs']+1):
        tic=time.perf_counter()
        train=np.r_[active,rng.choice(null,len(null)//6,replace=False)]
        batches=d.batches(train,4096,rng)
        trace=[]
        net.train()
        for i,g in enumerate(batches):
            info,rows=d.prepare(g,mode)
            z,p=net(**info)
            y=torch.from_numpy(d.y[rows]).float()
            loss,metrics=criterion(z,p,info['ok'],y,mode)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            step=epoch-1+i/len(batches)
            opt.param_groups[0]['lr']=.0003+.0017*min(1.,.2+step*4,1.-max(0.,step-2.)/(cfg['epochs']-2.))
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
            trace.append(metrics.numpy())
        avg=np.mean(trace,axis=0)
        assert np.isfinite(avg).all()
        stats['trace'].append(dict(epoch=epoch,loss=avg.tolist(),temp=net.temp.sigmoid().detach().tolist()))
        if epoch in cfg['avg']:snapshots.append({n:v.detach().clone() for n,v in net.state_dict().items()})
        print(k,epoch,avg.round(4),round(time.perf_counter()-tic,2),flush=True)
    net.load_state_dict({n:torch.stack([x[n] for x in snapshots]).mean(0) for n in snapshots[0]})
    for day in TGT[h]:
        assert day>=h
        x=predict(d,net,d.rows[d.day==day],mode)
        dest=CACHE/f'{k}_{day}.npy'
        np.save(dest,x)
        stats['predictions'][str(day)]=digest(dest)
        print(k,'predict',day,len(x),x.mean(0).round(3),flush=True)
    write(file,stats)
if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    CACHE.mkdir(exist_ok=True,parents=True,mode=0o700)
    OUT.mkdir(exist_ok=True,parents=True)
    d=Records('train')
    for s in SEEDS:
        for mode in sys.argv[1:] or MODES:
            for h in TGT:run(d,mode,h,s)
