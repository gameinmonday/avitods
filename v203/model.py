"""Permutation-equivariant set encoder with an explicit neighbourhood for each head."""
import torch, math
from torch import nn
from torch.nn import functional as F
class Compass(nn.Module):
    def __init__(self,width=96,mode='edge'):
        super().__init__()
        self.mode=mode
        self.word=nn.EmbeddingBag(32769,16,mode='sum',padding_idx=0)
        self.loc=nn.Embedding(2048,6)
        self.cat=nn.Embedding(128,8)
        self.inp=nn.Sequential(nn.Linear(width+4*16+6+8,80),nn.LayerNorm(80),nn.SiLU(),
            nn.Dropout(.13),nn.Linear(80,64),nn.LayerNorm(64),nn.SiLU())
        self.own=nn.Linear(64,3)
        self.qkv=nn.Linear(64,144,bias=False)
        self.update=nn.Sequential(nn.Linear(112,64),nn.LayerNorm(64),nn.SiLU(),
            nn.Dropout(.13),nn.Linear(64,3))
        self.base=nn.Parameter(torch.tensor([.45,.45,0.]))
        self.bias=nn.Parameter(torch.tensor([0.,-3.7,-2.5]))
        self.strength=nn.Parameter(torch.tensor([1.5,1.3,1.6,1.]))
    def words(self,z):
        n=z.size(0)
        z=z.reshape(n,-1)
        z=((z-1)%32768+1)*(z>0)
        return F.normalize(self.word(z),dim=-1,eps=.01)
    def forward(self,x,title,query,loc,cat,ok):
        b,s,_=x.shape
        q=self.words(query)[:,None,:].expand(-1,s,-1)
        t=self.words(title.flatten(0,1)).reshape(b,s,-1)
        z=torch.cat([x,2*q,2*t,5*q*t,2*(q-t).abs(),self.loc(loc%2048),self.cat(cat)[:,None,:].expand(-1,s,-1)],-1)
        u=self.inp(z)
        baseline=self.base*x[:,:,0,None]+self.bias
        own=self.own(u)+baseline
        if self.mode=='local':return own,own
        k,j,v=self.qkv(u).reshape(b,s,3,4,12).permute(2,0,3,1,4).unbind()
        att=(j@k.transpose(-1,-2))*(12**-.5)
        if self.mode=='edge':
            sim=t@t.transpose(1,2)
            price=torch.exp(-8*(x[:,:,1,None]-x[:,None,:,1]).abs())
            place=(loc[:,:,None]==loc[:,None,:]).float()
            seen=(x[:,None,:,7]>0).float()
            bias=torch.stack([sim,price+.5*place,seen*(1.+sim),x[:,None,:,17].expand(-1,s,-1)],1)
            att=att+bias*self.strength[None,:,None,None]
        mask=~ok[:,None,None,:] | (torch.eye(s,dtype=torch.bool)[None,None,:,:] & (ok.sum(1)>1)[:,None,None,None])
        a=F.softmax(att.masked_fill(mask,-1.e4),dim=-1)
        context=(a@v).transpose(1,2).reshape(b,s,48)
        return own+self.update(torch.cat([u,context],dim=-1)),own
def loss(pred,own,y,ok,mode):
    s,act,con=pred.unbind(-1)
    gain=y*ok
    rank=torch.arange(y.size(1),device=y.device)
    discount=(rank<10).float()/torch.log2(2.+rank)
    ideal=(torch.sort(gain,descending=True).values*discount).sum(1).clamp_min(1.)
    def listwise(s):
        return -(F.log_softmax(s.masked_fill(~ok,-1.e4),dim=1)*gain).sum(1).div(ideal).mean()
    main=listwise(s)
    teacher=listwise(own[:,:,0]) if mode!='local' else 0.
    # Detached change in NDCG for each preference reversal, normalized per display.
    with torch.no_grad():
        cur=s.masked_fill(~ok,-1.e4).argsort(1,descending=True).argsort(1)
        d=discount[cur]
        diff=(gain[:,:,None]-gain[:,None,:]).clamp_min(0)*(d[:,:,None]-d[:,None,:]).abs()*ok[:,None,:]
        w=diff/diff.sum((1,2),keepdim=True).clamp_min(1.e-5)
    pair=(F.softplus(s[:,None,:]-s[:,:,None])*w).sum((1,2)).mean()
    pos=(gain>0)
    action=F.binary_cross_entropy_with_logits(act[pos|ok],pos[ok].float())
    contact=F.binary_cross_entropy_with_logits(con,(gain==3).float(),reduction='none')
    aux=(contact*pos).sum()/pos.sum().clamp_min(1)
    total=main+.32*teacher+.65*pair+1.5*action+.35*aux
    return total,torch.stack([main,pair,action,aux]).detach()
