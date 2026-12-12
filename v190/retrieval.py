"""Label-free dual encoder for the matching of a query to its retrieved slate."""
import argparse,time,json,math
from v190.tokens import ROOT,TEMP,H,sha,np,build
from v19.bench import write
from evaluate import group_starts
import torch
from torch import nn
from torch.nn import functional as F
OUT=ROOT/'results_v190/learn'
CONFIG=dict(width=40,epochs=15,batch=256,block=16,titles=8,seed=190101,noise=.11)
DAYS={1:[1,4],2:[2],3:[3,4],5:['test']}
HEAD=['retrieval','set_coherence','predicted_ctr','pair_preference','conditional','residual','title_popularity','common']
def data(part):
    fetch=lambda k:np.load(ROOT/f'cache/{k}_{part}.npy',mmap_mode='r')
    tokens=lambda k:np.load(TEMP/f'{part}_{k}.npy',mmap_mode='r')
    g=fetch('g');s=group_starts(g);n=np.diff(np.r_[s,len(g)])
    assert np.all(g[s]==np.arange(len(s)))
    x=fetch('X');logit=np.log(np.maximum(x[:,0],.0001)/np.maximum(1.-x[:,0],.0001))
    mean=np.add.reduceat(logit,s)/n
    centered=logit-mean[g]
    std=np.sqrt(np.maximum(.001,np.add.reduceat(centered**2,s)/n))
    z=np.clip(centered/(.05+std[g]),-3,3).astype('float32')
    return dict(s=s,n=n,q=tokens('query'),t=tokens('title'),d=fetch('day')[s],g=g,c=x[s,3].astype(int),target=z)
class Tower(nn.Module):
    def __init__(self,width=40,noise=.11):
        super().__init__()
        self.bag=nn.EmbeddingBag(2*H+1,width,mode='sum',padding_idx=0,sparse=True)
        self.register_buffer('scale',torch.ones(2*H+1))
        self.mix=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,64),nn.SiLU(),nn.Dropout(noise),nn.Linear(64,width))
        self.attitude=nn.Sequential(nn.Linear(width*3+1,48),nn.LayerNorm(48),nn.SiLU(),nn.Dropout(.12),nn.Linear(48,1))
        self.salience=nn.Linear(width,1)
        self.drop=nn.Dropout(noise)
        with torch.no_grad():
            nn.init.normal_(self.bag.weight,0,.15)
            self.bag.weight[0].zero_()
    def embed(self,codes):
        z=codes.flatten(1).long()
        w=self.scale[z]
        if self.training:
            w=w*torch.empty_like(w).bernoulli_(.92)
        x=self.bag(z,per_sample_weights=w)/torch.sqrt(torch.square(w).sum(1,keepdim=True).clamp(min=1.))
        return F.normalize(x+self.mix(x)*.5,dim=1,eps=.01)
    def pair(self,q,t):
        same=(q*t).sum(1,keepdim=True)
        val=self.attitude(torch.cat([q,t,q*t*5,same],1)).flatten()
        taste=self.salience(t).flatten()
        return same.flatten(),val,taste
def batches(d,fit,rng,cfg):
    # Shuffle within categories, then mix category blocks in a batch.
    ids=fit[np.lexsort((rng.random(len(fit)),d['c'][fit]))]
    pieces=np.split(ids,np.arange(cfg['block'],len(ids),cfg['block']))
    order=rng.permutation(len(pieces))
    idx=np.concatenate([pieces[j] for j in order])
    for i in range(0,len(idx),cfg['batch']):
        group=idx[i:i+cfg['batch']]
        if len(group)<4:continue
        n=d['n'][group,None]
        # Random circular shifts of a systematic sample, without duplication if n>=k.
        k=cfg['titles']
        grid=(rng.random((len(group),1))+np.arange(k)[None,:]/k)%1.
        rows=(d['s'][group,None]+np.floor(grid*n).astype(int)).ravel()
        yield group,rows
def counts(d,fit):
    out=np.bincount(d['q'][fit].ravel(),minlength=2*H+1)
    for start in range(0,len(fit),1500):
        group=fit[start:start+1500]
        n=d['n'][group]
        ix=np.repeat(d['s'][group]-n.cumsum()+n,n)+np.arange(n.sum())
        out+=np.bincount(d['t'][ix].ravel(),minlength=2*H+1)
    out[0]=0
    return out
def fit(d,until,cfg):
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed'])
    rng=np.random.default_rng(cfg['seed'])
    idx=np.flatnonzero(d['d']<until)
    model=Tower(cfg['width'],cfg['noise'])
    ct=counts(d,idx)
    with torch.no_grad():
        scale=ct/(ct+3.)*np.clip((300./(ct+1))**.1,.4,1.35)
        scale[H+1:]*=.52
        model.scale.copy_(torch.tensor(scale,dtype=torch.float32))
    opt1=torch.optim.SparseAdam(model.bag.parameters(),lr=.011)
    opt2=torch.optim.AdamW([p for k,p in model.named_parameters() if not k.startswith('bag.')],lr=.003,weight_decay=.012)
    report=[]
    for epoch in range(cfg['epochs']):
        for opt in [opt1,opt2]:
            if epoch==int(cfg['epochs']*.75):
                opt.param_groups[0]['lr']*=.35
        model.train();stat=[]
        for grp,row in batches(d,idx,rng,cfg):
            m,k=len(grp),cfg['titles']
            q=model.embed(torch.from_numpy(d['q'][grp]))
            t=model.embed(torch.from_numpy(d['t'][row]))
            ctx=F.normalize(t.view(m,k,-1).mean(1),dim=1,eps=.01)
            # Other slates in the batch provide negatives, with hard negatives from the same category.
            category=torch.from_numpy(d['c'][grp])
            cweight=(category[:,None]==category[None,:]).float()*.8
            ids=torch.arange(m)
            z=11.*(q@ctx.T)+cweight
            loss_retrieval=(F.cross_entropy(z,ids)+F.cross_entropy(z.T,ids))*.5
            first=t.view(m,k,-1)[:,0]
            x=8.*(first@q.T)+cweight
            loss_pair=F.cross_entropy(x,ids)
            context=F.normalize(t.view(m,k,-1)[:,1:].mean(1),dim=1)
            loss_slate=F.cross_entropy(9.*(first@context.T)+cweight,ids)
            y=torch.from_numpy(d['target'][row]).view(m,k)
            sim,match,pop=model.pair(q.repeat_interleave(k,0),t)
            pred=(match+pop+sim*.3).view(m,k)
            loss_ctr=F.smooth_l1_loss(pred-pred.mean(1,keepdim=True),y-y.mean(1,keepdim=True),beta=.55)
            loss=loss_retrieval+.5*loss_pair+.45*loss_slate+1.6*loss_ctr
            opt1.zero_grad(set_to_none=True);opt2.zero_grad(set_to_none=True)
            loss.backward();opt1.step();opt2.step()
            stat.append([loss_retrieval.item(),loss_pair.item(),loss_slate.item(),loss_ctr.item(),(z.argmax(1)==ids).float().mean().item()])
        summary=np.mean(stat,axis=0).tolist()
        assert np.isfinite(summary).all()
        report.append(summary)
        print('fit',until,'epoch',epoch+1,'retrieval/pair/slate/ctr/acc',np.round(summary,4),flush=True)
    stats=dict(groups=len(idx),rows=int(d['n'][idx].sum()),train_days=list(range(until)),parameters=sum(p.numel() for p in model.parameters()),epochs=report)
    return model.eval(),stats
@torch.inference_mode()
def predict(model,d,day):
    out=[]
    valid=np.arange(len(d['n'])) if day=='test' else np.flatnonzero(d['d']==day)
    for i in range(0,len(valid),350):
        idx=valid[i:i+350];n=d['n'][idx]
        row=np.repeat(d['s'][idx]-n.cumsum()+n,n)+np.arange(n.sum())
        query=torch.from_numpy(np.repeat(np.arange(len(n)),n))
        q=model.embed(torch.from_numpy(d['q'][idx]))
        t=model.embed(torch.from_numpy(d['t'][row]))
        u=q[query]
        context=torch.zeros((len(idx),t.shape[1])).index_add_(0,query,t)[query]-t
        context=F.normalize(context,dim=1,eps=.01)
        sim,match,pop=model.pair(u,t)
        focus=(context*t).sum(1)
        toward=(context*u).sum(1)
        weight=torch.from_numpy(np.exp(.6*d['target'][row]))
        fav=weight[:,None]*t
        centroid=torch.zeros((len(idx),t.shape[1])).index_add_(0,query,fav)[query]-fav
        fav=F.normalize(centroid,dim=1,eps=.01)
        c=(t*fav).sum(1)
        out.append(torch.stack([sim,focus,match+pop+.3*sim,match,sim-focus*toward,c-focus,pop,focus-sim*toward],1).numpy())
    result=np.concatenate(out)
    assert np.isfinite(result).all() and len(result)==d['n'][valid].sum()
    return result
def run(until,seed):
    start=time.monotonic()
    cfg={**CONFIG,'seed':seed}
    build('train')
    d=data('train')
    model,stats=fit(d,until,cfg)
    info=dict(config=cfg,stats=stats,sources={name:sha(ROOT/name) for name in ['v190/tokens.py','v190/retrieval.py']},features=HEAD,predictions={})
    if until==5:
        build('test')
        d=data('test')
    for day in DAYS[until]:
        pred=predict(model,d,day)
        path=TEMP/f'net_{seed}_{until}_{day}.npy'
        np.save(path,pred)
        info['predictions'][str(day)]=sha(path)
    write(OUT/f'net_{seed}_{until}.json',info)
    print('done',until,seed,time.monotonic()-start,flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('until',nargs='+',type=int,choices=list(DAYS))
    cli.add_argument('--seed',type=int,default=CONFIG['seed'])
    args=cli.parse_args()
    for until in args.until:run(until,args.seed)
