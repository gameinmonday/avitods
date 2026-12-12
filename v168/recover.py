"""Estimate which offers resemble those actually opened, using historical item views as a self-supervised task."""
from dataclasses import dataclass
import torch
from torch import nn
from v164.context import np,pd,ROOT,current,write,digest,against,trial
from v31.intent import OUT as WORDS
OUT=ROOT/'results_v168/recover'
NAMES=['affinity','recent','linear']
SPEC=dict(primary='affinity',anchor='V161 repeated',sources={p:digest(ROOT/p) for p in ['v31/intent.py','v164/context.py']},
 hypothesis='Recover a second previously viewed listing given a first one and its slate. Transfer only the pair-matching head to new offers. Compare with a linear pair head. Previous item views are the only labels. No contest targets or ranking labels in the fit.',
 fit='Train on previous dates, freeze after D2 for D3 and D4. Day 0 unchanged. One softmax for each prior anchor against all other offers. Uniform positive mass over remaining previously viewed listings. Each training slate receives equal weight. Nonpersonalized main effects, plus price, age, extra title term and pCTR alignment. No candidate history as input.',
 seed=16801,epochs=10,batch=192,lr=.012,decay=.02,
 rule='For each unseen listing compute the average centered pair logit over previous views weighted by age and repeated viewing. Apply .09 times affinity clipped to ±1.25. Controls use recent views under 48 h, or linear affinity.',
 gate='Positive early, D3 with 3/5 parts, D4, all and late, positive weighted all and late vs V161. Review contacts, temporal and missing history checks.')
@dataclass
class Pairs:
    main:np.ndarray
    pair:np.ndarray
    source:np.ndarray
    row:np.ndarray
    slate:np.ndarray
    length:np.ndarray
    viewed:np.ndarray
    total:np.ndarray

def pairs(b,a):
    part='test' if b.d.name=='test' else 'train'
    ok=a[:,8]>0
    g=np.repeat(np.arange(len(b.starts)),b.sizes)
    count=np.add.reduceat(ok.astype(int),b.starts)
    src=np.flatnonzero(ok&(b.sizes[g]>1))
    q=g[src]
    n=b.sizes[q]-1
    anchor=np.repeat(src,n)
    row=np.repeat(b.starts[q]-n.cumsum()+n,n)+np.arange(n.sum())
    row+=row>=anchor
    np.testing.assert_array_equal(g[row],g[anchor])
    assert (row!=anchor).all()
    terms=np.load(WORDS/f'{part}_modifiers.npy',mmap_mode='r')[b.d.rows]
    left,right=terms[anchor],terms[row]
    hit=((left[:,:,None]==right[:,None,:])&(left[:,:,None]>0)).any(axis=2).sum(axis=1)
    u=(left>0).sum(1);v=(right>0).sum(1)
    lp=np.log1p(a[:,1].clip(min=0))
    age=np.log1p(a[:,2].clip(min=0))
    p=np.log(a[:,0].clip(min=.001))
    price_gap=abs(lp[row]-lp[anchor]);age_gap=abs(age[row]-age[anchor])
    pc_gap=abs(p[row]-p[anchor])
    alignment=np.column_stack([hit>0,hit>=2,hit/np.maximum(u,1),hit/np.maximum(v,1),hit/np.maximum(u+v-hit,1),
        np.exp(-price_gap/.55),np.exp(-price_gap/.12),price_gap==0,np.exp(-age_gap),age_gap<.1,
        np.exp(-pc_gap),np.exp(-pc_gap/.2),a[anchor,3]==a[row,3],a[anchor,4]==a[row,4]])
    main=np.column_stack([a[row,0],a[row,16],(a[row,17]/3).clip(-1,1),a[row,23],a[row,28],a[row,41],
        (lp[row]/12).clip(0,1),(age[row]/6).clip(0,1),v/12.])
    def center(x):
        x=np.nan_to_num(x.astype(float),nan=0.,posinf=0.,neginf=0.)
        off=np.add.reduceat(x,n.cumsum()-n,axis=0)/n[:,None]
        return (x-np.repeat(off,n,axis=0)).astype('f')
    return Pairs(center(main),center(alignment),anchor,row,q,n,ok[row],count[q])
class Match(nn.Module):
    def __init__(self,linear=False):
        super().__init__()
        self.prior=nn.Sequential(nn.Linear(9,8),nn.Tanh(),nn.Linear(8,1,bias=False))
        self.pair=nn.Linear(14,1,bias=False) if linear else nn.Sequential(nn.Linear(14,8),nn.Tanh(),nn.Linear(8,1,bias=False))
    def forward(self,x):
        return (self.prior(x[...,:9])+self.pair(x[...,9:])).squeeze(-1)
def examples(d):
    f=d.total>1
    ids=np.flatnonzero(f)
    widths=d.length[ids]
    offset=d.length.cumsum()-d.length
    i=offset[ids,None]+np.arange(widths.max())
    valid=i<offset[ids,None]+widths[:,None]
    i[~valid]=0
    x=np.column_stack([d.main,d.pair])[i]
    probs=(d.viewed[i]&valid)/(d.total[ids,None]-1)
    np.testing.assert_allclose(probs.sum(1),1,rtol=0,atol=1e-12)
    return x,valid,probs,1./d.total[ids]
def stack(history):
    n=max(x.shape[1] for x,*_ in history)
    vals=[]
    for j in range(4):
        def pad(x):
            if j==3:return x
            return np.pad(x,[(0,0),(0,n-x.shape[1])]+([(0,0)] if x.ndim==3 else []))
        vals.append(torch.tensor(np.concatenate([pad(h[j]) for h in history]),dtype=torch.bool if j==1 else torch.float32))
    return vals
def fit(history,linear):
    torch.manual_seed(SPEC['seed'])
    model=Match(linear)
    opt=torch.optim.AdamW(model.parameters(),lr=SPEC['lr'],weight_decay=SPEC['decay'])
    x,valid,y,w=stack(history)
    for _ in range(SPEC['epochs']):
        for i in torch.randperm(len(x)).split(SPEC['batch']):
            logits=model(x[i]).masked_fill(~valid[i],-1e5)
            loss=-((logits.log_softmax(1)*y[i]).sum(1)*w[i]).sum()/w[i].sum()
            opt.zero_grad();loss.backward();opt.step()
    return model.eval()
@torch.no_grad()
def transfers(model,a,d):
    pred=model.pair(torch.tensor(d.pair)).numpy().ravel().astype(float)
    avg=np.add.reduceat(pred,d.length.cumsum()-d.length)/d.length
    pred-=np.repeat(avg,d.length)
    use=(a[d.row,8]==0)
    lag=np.nan_to_num(a[d.source,10].astype(float),nan=169.)
    w=np.exp(-lag/96.)*(1+.35*(a[d.source,8]>1))*use
    def delta(w):
        total=np.bincount(d.row,weights=w,minlength=len(a))
        value=np.bincount(d.row,weights=w*pred,minlength=len(a))
        return .09*np.clip(value/np.maximum(total,.5),-1.25,1.25)
    return delta(w),delta(w*(lag<48))
@torch.no_grad()
def evaluate(model,example):
    x,valid,y,w=stack([example])
    logits=model(x).masked_fill(~valid,-1e5)
    uncond=model.prior(x[...,:9]).squeeze(-1).masked_fill(~valid,-1e5)
    def nll(z):return float(-((z.log_softmax(1)*y).sum(1)*w).sum()/w.sum())
    return dict(slate_loss=nll(logits),without_pair=nll(uncond),parameters=sum(p.numel() for p in model.parameters()))
class Probe:
    def __init__(self):self.history=[]
    def __call__(self,b,a,z):
        day=int(b.d.name)
        assert len(self.history)==min(3,day)
        base=current(b,a,z)[0]
        data=pairs(b,a)
        sample=examples(data)
        info=dict(anchors=len(data.length),pairs=len(data.row),multi=int(np.count_nonzero(data.total>1)),
                  slates=int(np.unique(data.slate[data.total>1]).size),dates=list(range(len(self.history))))
        if day==0:
            d={k:np.zeros_like(base) for k in NAMES}
        else:
            net=fit(self.history,False);linear=fit(self.history,True)
            info['affinity']=evaluate(net,sample)
            info['linear']=evaluate(linear,sample)
            default,recent=transfers(net,a,data)
            d=dict(affinity=default,recent=recent,linear=transfers(linear,a,data)[0])
            assert all(not np.any(v[a[:,8]>0]) for v in d.values())
        if day<3:self.history.append(sample)
        write(OUT/f'coverage_{day}.json',info)
        print(day,info,flush=True)
        return {k:base+v for k,v in d.items()}
if __name__=='__main__':
    torch.set_num_threads(1)
    trial('v168/recover.py',SPEC,OUT,Probe(),NAMES)
    against(OUT,NAMES)
