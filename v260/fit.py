"""Chronological fits for a price, age and pCTR teacher with attention."""
from pathlib import Path
import tempfile,os,time,sys,json
import numpy as np
import torch
from v243.fit import ROOT,Blocks,parts,split,digest,write
from v260.model import Transfer,loss,summarize

CACHE=Path(os.environ.get('AVITO_260','/dev/shm/avito260'))
OUT=ROOT/'results_v260/fit'
TAGS=['a','b','h1','h2','h3']
SEEDS=[260101,260102,260103]
EPOCHS=6


def thin(x,hours,cuts):
    """Match the V216 definition of a missing recent item view."""
    remove=(x[:,:,7]>0)&(hours<cuts[:,None])
    if not remove.any():return x
    for j in [7,9,40,41,42,48,50]:
        x[:,:,j][remove]=0
    return x


def censor(batch,rows,hours,cuts):
    x=batch['x'].numpy()
    ok=batch['ok'].numpy()
    thin(x,hours[rows],cuts)
    share=((x[:,:,7]>0)&ok).sum(1)/ok.sum(1)
    x[:,:,43]=np.rint(np.minimum(3.9,share*4.)*32.)[:,None]/32.


def predict(net,data,test):
    net.eval()
    out=np.empty((len(data.group),4),np.float32)
    with torch.inference_mode():
        for g in data.batches(np.flatnonzero(test),4096):
            feat,rows=data.batch(g)
            ok=feat['ok'].numpy()
            v=summarize(net(**feat)).numpy()
            out[rows[ok]]=v[ok]
    values=out[np.repeat(test,data.sizes)]
    assert np.isfinite(values).all()
    return values


def run(d,hours,mode,seed,tag):
    name=f'{mode}_{seed}_{tag}'
    meta=OUT/f'{name}.json'
    spec=dict(mode=mode,seed=seed,tag=tag,epochs=EPOCHS,source={p:digest(ROOT/p) for p in [
        'v203/data.py','v216/seed.py','v243/fit.py','v243/model.py','v260/model.py','v260/fit.py']})
    if meta.exists():
        r=json.loads(meta.read_text())
        assert r['params']==spec
        if all((CACHE/f).exists() and digest(CACHE/f)==h for f,h in r['hashes'].items()):
            print('reused',name,flush=True)
            return
    train,tests=parts(d,tag)
    active=d.rows[train&d.positive]
    null=d.rows[train&~d.positive]
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    thin_rng=np.random.default_rng(seed+10000)
    net=Transfer(mode if mode!='full' else 'detached')
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.030)
    rec=dict(params=spec,parameters=sum(p.numel() for p in net.parameters()),active=len(active),null=len(null),
             hashes={},trace=[])
    print('start',name,rec['parameters'],flush=True)
    for epoch in range(EPOCHS):
        tic=time.perf_counter()
        net.train()
        selection=np.r_[active,rng.choice(null,size=len(null)//3,replace=False)]
        batches=d.batches(selection,3584,rng)
        vals=[]
        for i,g in enumerate(batches):
            batch,rows=d.batch(g)
            if mode!='full':
                cuts=thin_rng.choice([0,24,48,72,96],size=len(g),p=[.6,.1,.1,.1,.1])
                censor(batch,rows,hours,cuts)
            pred=net(**batch)
            y=torch.from_numpy(d.y[rows]).float()
            total,parts_loss=loss(pred,y,batch['ok'])
            opt.zero_grad(set_to_none=True)
            total.backward()
            step=epoch+i/len(batches)
            opt.param_groups[0]['lr']=.00022+.00178*min(1.,.15+step*4,1.-max(0.,step-2.)/(EPOCHS-2))
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
            vals.append(parts_loss.numpy())
        avg=np.mean(vals,axis=0)
        assert np.isfinite(avg).all()
        rec['trace'].append(avg.tolist())
        print(name,epoch+1,avg.round(4),round(time.perf_counter()-tic,2),flush=True)
    if tag in ('h1','h3','h5'):
        path=CACHE/f'{name}.pt'
        torch.save(net.state_dict(),path)
        rec['hashes'][path.name]=digest(path)
    if tag=='h5':
        data=Blocks('test')
        tests={'test':np.ones(len(data.day),bool)}
    else:data=d
    for target,keep in tests.items():
        y=predict(net,data,keep)
        fn=CACHE/f'{name}_{target}.npy'
        np.save(fn,y)
        rec['hashes'][fn.name]=digest(fn)
    write(meta,rec)
    print('done',name,flush=True)


def load(d,mode,seed,day,h):
    def file(tag):
        key=f'{mode}_{seed}_{tag}'
        r=json.loads((OUT/f'{key}.json').read_text())
        x=CACHE/f'{key}_{day}.npy'
        assert digest(x)==r['hashes'][x.name]
        return np.load(x)
    if h==0:
        codes=split(d)
        mask=d.day==0
        fold=np.repeat(codes[mask],d.sizes[mask])
        y=np.empty((len(fold),4),np.float32)
        for k,t in enumerate(['a','b']):
            y[fold==k]=file(t)
        return y
    return file(f'h{h}')


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    CACHE.mkdir(exist_ok=True,mode=0o700,parents=True)
    data=Blocks('train')
    hours=np.load(ROOT/'cache/X_train.npy',mmap_mode='r')[:,10].copy()
    for seed in map(int,sys.argv[2].split(',')):
        for t in sys.argv[3:] or TAGS:
            run(data,hours,sys.argv[1],seed,t)
