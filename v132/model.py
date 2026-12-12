"""Four learned pools of competing listings, with leave-one-out weighted means."""
import torch
from torch import nn
from v107.model import SlateNet
from v109.train import expanded as backbone

class CompetitionNet(SlateNet):
    def __init__(self,feature_count,adaptive=True):
        super().__init__(feature_count)
        self.adaptive=adaptive
        self.importance=nn.Linear(40,4,bias=False)
        self.value=nn.Linear(40,16,bias=False)
        self.comparison=nn.Sequential(nn.Linear(48,12),nn.SiLU(),nn.Linear(12,2,bias=False))
        nn.init.zeros_(self.comparison[-1].weight)
    def competition(self,hidden,slate,counts):
        n=len(counts)
        # Each of the four pools has its own relevance score and four values.
        if self.adaptive:
            weight=self.importance(hidden).clamp(-3.,3.).exp()
        else:
            weight=hidden.new_ones((len(hidden),4))
        own=self.value(hidden).reshape(-1,4,4)
        def other(x):
            total=x.new_zeros((n,*x.shape[1:]))
            return total.index_add_(0,slate,x)[slate]-x
        mass=other(weight)
        avg=other(weight[:,:,None]*own)/mass.clamp_min(1e-3)[:,:,None]
        avg=torch.where((counts[slate]>1)[:,None,None],avg,own)
        return avg,own
    def forward(self,query,title,inverse,numerical,category,slate,counts):
        qw,qp,qm=self.tokens(query)
        tw,tp,tm=self.tokens(title)
        qw,qp,qm=qw[inverse],qp[inverse],qm[inverse]
        similarities=torch.bmm(qw,tw.transpose(1,2))
        by_q,nearest=similarities.masked_fill(~tm[:,None,:],-1.).max(dim=2)
        by_t=similarities.masked_fill(~qm[:,:,None],-1.).amax(dim=1)
        by_q=by_q*qm
        by_t=by_t*tm
        q_len=qm.sum(1).clamp_min(1)
        t_len=tm.sum(1).clamp_min(1)
        matched=tw.gather(1,nearest[:,:,None].expand(-1,-1,12))
        pairs=(qw*matched*qm.unsqueeze(2)).sum(1)/q_len[:,None]
        alignment=torch.stack((by_q.sum(1)/q_len,by_t.sum(1)/t_len,
                               by_q.masked_fill(~qm,1.).amin(1)*qm.any(1),by_q.amax(1)),dim=1)
        text=self.text(torch.cat((qp,tp,qp*tp,pairs,alignment),dim=1))
        hidden=self.shared(torch.cat((numerical,text,self.category(category[:,0]),self.location(category[:,1])),dim=1))
        out=self.outputs(hidden)+self.direct(numerical)
        def avg(z):
            buf=z.new_zeros(len(counts),z.shape[1])
            return buf.index_add_(0,slate,z)/counts[:,None]
        center=hidden-avg(hidden)[slate]
        invsd=(.04+avg(center.square())).rsqrt()[slate]
        norm=(center*invsd).clamp(-4.,4.)
        out=out+self.adjust(torch.cat((hidden,norm),dim=1))
        avg,own=self.competition(hidden,slate,counts)
        diff=(own-avg).reshape(-1,16)
        out=out+self.comparison(torch.cat((own.reshape(-1,16),diff,diff.abs()),dim=1))
        return out[:,0]+.32*numerical[:,0],out[:,1],self.teacher(text).flatten()

def expanded(count,adaptive):
    initial=backbone(count)
    model=CompetitionNet(count,adaptive)
    missing,extra=model.load_state_dict(initial.state_dict(),strict=False)
    assert not extra and len(missing)==5
    with torch.no_grad():
        for k,v in initial.state_dict().items():assert torch.equal(v,model.state_dict()[k])
    return model
