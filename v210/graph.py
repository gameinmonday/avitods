"""Conserving pairwise interactions in a tiny listwise ranker."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
class Duel(nn.Module):
    def __init__(self,width=128,mode='duel'):
        super().__init__()
        self.mode=mode
        self.category=nn.Embedding(128,5)
        self.local=nn.Sequential(nn.Linear(width+5,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.18),
            nn.Linear(64,32),nn.LayerNorm(32),nn.SiLU())
        self.base=nn.Linear(32,3)
        self.pair=nn.Linear(32,4,bias=False)
        self.key=nn.Linear(32,16,bias=False)
        self.curve=nn.Parameter(torch.tensor([.45,.65,0.]))
        self.prior=nn.Parameter(torch.tensor([0.,-3.1,-3.6]))
        self.edge=nn.Parameter(torch.tensor([[2.,.4,0.,0.,0.,0.,0.],[0.,2.,.3,.5,0.,1.5,0.],[.5,.4,.5,0.,2.,0.,.5],[0.,0.,0.,1.,0.,0.,0.]]))
        self.temp=nn.Parameter(torch.full((4,),-1.6))
    def forward(self,x,ok,cat,relations,logit):
        b,s,_=x.shape
        u=self.local(torch.cat([x,self.category(cat)[:,None,:].expand(-1,s,-1)],2))
        pred=self.base(u)+self.prior+self.curve*logit[:,:,None]
        z=pred[:,:,0]
        if self.mode=='local':return z,pred
        k=self.key(u).reshape(b,s,4,4).transpose(1,2)
        att=(k@k.transpose(2,3))*.5
        att=att+F.linear(relations,self.edge).permute(0,3,1,2)
        mask=ok[:,None,None,:]&ok[:,None,:,None]&~torch.eye(s,dtype=torch.bool)[None,None,:,:]
        edge=torch.softmax(att.masked_fill(~mask,-1.e4),dim=-1)*mask
        quality=self.pair(u).transpose(1,2)
        # Each pair exchanges gain. Symmetric weights make net flow zero, including in short slates.
        w=.5*(edge+edge.transpose(2,3))
        flow=(w*torch.tanh(quality[:,:,:,None]-quality[:,:,None,:])).sum(3)
        add=(flow*self.temp.sigmoid()[None,:,None]).sum(1)
        return z+add,pred
def criterion(raw,pred,ok,y,mode):
    y=y*ok
    rank=torch.arange(y.shape[1])
    disc=torch.where(rank<10,1./torch.log2(2.+rank),0.)
    idcg=(y.sort(dim=1,descending=True).values*disc).sum(1)
    gain=y/idcg.clamp_min(1.)[:,None]
    def nll(z):
        return -(F.log_softmax(z.masked_fill(~ok,-1.e4),1)*gain).sum(1).mean()
    main=nll(raw)
    own,action,conv=pred.unbind(-1)
    val=nll(own) if mode!='local' else 0.
    pos=(y>0)
    act=F.binary_cross_entropy_with_logits(action[ok],pos[ok].float())
    con=(F.binary_cross_entropy_with_logits(conv,(y==3).float(),reduction='none')*pos).sum()/pos.sum().clamp_min(1.)
    # Soft ranks count expected pair inversions. A smooth gate around 10.5
    # targets turnover at the tenth place. This is a training surrogate only.
    if mode=='duel':
        score=raw.masked_fill(~ok,-1.e4)
        scale=.48
        rank=.5+(torch.sigmoid((score[:,None,:]-score[:,:,None])/scale)*ok[:,None,:]).sum(2)
        benefit=(torch.sigmoid((10.5-rank)/1.2)/torch.log2(1.+rank))
        objective=(benefit*gain).sum(1).mean()
    else:
        objective=raw.new_zeros(())
    total=main+.25*val+2.*act+.12*con-.8*objective
    return total,torch.stack([main,act,con,objective]).detach()
