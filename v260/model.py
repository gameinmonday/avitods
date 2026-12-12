"""Set attention with label-free price, age and click-rate teachers."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from v243.model import CONTENT, block, mean


def repeat(v,m):
    return v[:,None].expand(-1,m,-1)


def robust(x,mu,scale):
    return scale.log()+2.*torch.log1p(((x-mu)/scale).square()/3.)


class Encoder(nn.Module):
    """Only self-supervision updates word codes in detached mode."""
    def __init__(self):
        super().__init__()
        self.word=nn.EmbeddingBag(32769,16,mode='sum',padding_idx=0)
        self.category=nn.Embedding(128,8)
        self.loc=nn.Embedding(2048,6)
        self.syntax=nn.Sequential(block(78,64,.10),block(64,40))
        self.aux=nn.Linear(40,4)
        self.content=nn.Sequential(block(len(CONTENT)+40+4,64,.08),block(64,40))
        self.ctr=nn.Sequential(block(80,40),nn.Linear(40,3))
        self.register_buffer('cols',torch.tensor(CONTENT))

    def words(self,z):
        z=z.flatten(1)
        return F.normalize(self.word(((z-1)%32768+1)*(z>0)),dim=-1,eps=.01)

    def forward(self,x,title,query,loc,cat,ok):
        n,m=ok.shape
        q=repeat(self.words(query),m)
        t=self.words(title.flatten(0,1)).reshape(n,m,-1)
        geo=torch.cat([self.loc(loc%2048),repeat(self.category(cat),m)],-1)
        u=self.syntax(torch.cat([2*t,2*q,4*t*q,2*(t-q).abs(),geo],-1))
        mu,uncert=self.aux(u).chunk(2,-1)
        scales=.12+F.softplus(uncert)
        raw=x[:,:,1:3]
        gap=((raw-mu)/scales).clamp(-4.,4.)
        cond=torch.cat([gap,scales],-1)
        content=self.content(torch.cat([u,cond.detach(),x.index_select(-1,self.cols)],-1))
        ctr,z,rho=self.ctr(torch.cat([content,mean(content,ok).expand(-1,m,-1)],-1)).unbind(-1)
        sigma=.15+F.softplus(rho)
        relative=x[:,:,18]-z
        signal=torch.stack([ctr,z,sigma,((x[:,:,0]-ctr)/sigma).clip(-4,4),relative],-1)
        features=torch.cat([content,cond,signal],-1)
        if self.training:
            target=robust(x[:,:,0],ctr,sigma)+.45*F.smooth_l1_loss(z,x[:,:,18],reduction='none')
            amounts=robust(raw,mu,scales)
            aux=torch.stack([(v*ok).sum()/ok.sum() for v in [target,amounts[:,:,0],amounts[:,:,1]]])
        else:
            aux=None
        return features,t,geo,aux


class Transfer(nn.Module):
    def __init__(self,mode):
        super().__init__()
        assert mode in ('detached','joint','partial','plain')
        self.mode=mode
        self.encoder=Encoder()
        self.rank=nn.Sequential(block(96+49+14,96,.14),block(96,64))
        self.local=nn.Linear(64,3)
        self.attend=nn.Linear(64,4*3*10,bias=False)
        self.project=nn.Sequential(block(64+40,64,.13),nn.Linear(64,3))
        self.bias=nn.Parameter(torch.tensor([.45,.52,.06]))
        self.offset=nn.Parameter(torch.tensor([0.,-3.70,-2.5]))
        self.bonus=nn.Parameter(torch.tensor([1.5,1.3,1.6,1.]))

    def forward(self,x,title,query,loc,cat,ok):
        n,m=ok.shape
        f,t,geo,aux=self.encoder(x,title,query,loc,cat,ok)
        if self.mode!='joint':
            t=t.detach()
            if self.mode=='partial':
                f=f.detach()+.05*(f-f.detach())
            elif self.mode=='plain':
                f=f.detach()*0
                t=t*0
            else:
                f=f.detach()
        u=self.rank(torch.cat([x,f,geo],-1))
        own=self.local(u)+self.offset+x[:,:,0,None]*self.bias
        # Similar words, price analogues, previously viewed neighbours and pCTR.
        q,k,v=self.attend(u).view(n,m,3,4,10).permute(2,0,3,1,4).unbind()
        sim=t@t.transpose(1,2)
        price=torch.exp(-8*(x[:,:,1,None]-x[:,None,:,1]).abs())
        seen=(x[:,None,:,7]>0).float()
        rel=x[:,None,:,17].expand(-1,m,-1)
        bias=torch.stack([sim,price+.5*sim,seen*(1.+sim),rel],1)
        logits=(q@k.transpose(-1,-2))*(10**-.5)+self.bonus[None,:,None,None]*bias
        mask=~ok[:,None,None,:]|(torch.eye(m,dtype=torch.bool)[None,None]&(ok.sum(1)>1)[:,None,None,None])
        att=F.softmax(logits.masked_fill(mask,-1.e4),dim=-1)
        context=(att@v).transpose(1,2).reshape(n,m,-1)
        return own+self.project(torch.cat([u,context],-1)),own,aux


def loss(outputs,y,ok):
    pred,own,aux=outputs
    s,act,con=pred.unbind(-1)
    gain=y*ok
    rank=torch.arange(y.size(1))
    discount=(rank<10).float()/torch.log2(2.+rank)
    ideal=(torch.sort(gain,descending=True).values*discount).sum(1).clamp_min(1.)
    def listwise(s):
        return -(F.log_softmax(s.masked_fill(~ok,-1.e4),dim=1)*gain).sum(1).div(ideal).mean()
    main=listwise(s)
    local=listwise(own[:,:,0])
    pos=gain>0
    i,j=torch.where(pos)
    with torch.no_grad():
        cur=s.masked_fill(~ok,-1.e4).argsort(1,descending=True).argsort(1)
        d=discount[cur]
        diff=(gain[i,j,None]-gain[i]).clamp_min(0)*(d[i,j,None]-d[i]).abs()*ok[i]
        denom=s.new_zeros(len(gain)).index_add_(0,i,diff.sum(1))
        w=diff/denom[i,None].clamp_min(1.e-5)
    pair=(F.softplus(s[i]-s[i,j,None])*w).sum()/len(gain)
    action=F.binary_cross_entropy_with_logits(act[ok],pos[ok].float())
    contact=F.binary_cross_entropy_with_logits(con,(gain==3).float(),reduction='none')
    contact=(contact*pos).sum()/pos.sum().clamp_min(1.)
    task=main+.32*local+.65*pair+1.5*action+.35*contact
    total=task+.35*aux[0]+.10*aux[1]+.05*aux[2]
    return total,torch.stack([main,pair,action,contact,*aux]).detach()


def summarize(outputs):
    pred,own,_=outputs
    s,a,c=pred.unbind(-1)
    expected=F.logsigmoid(a)+torch.log1p(2*torch.sigmoid(c))
    return torch.stack([s,expected,c,own[:,:,0]],-1)
