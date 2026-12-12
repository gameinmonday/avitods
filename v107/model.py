"""V85 with learnable query-wise normalization of latent candidate coordinates."""
import numpy as np
import torch
from torch import nn
from v6.tiny import TinyRanker

class SlateNet(TinyRanker):
    def __init__(self,feature_count):
        super().__init__(feature_count)
        # Initialization and all original weights are matched to the V85 seed.
        self.adjust=nn.Sequential(nn.Linear(80,16),nn.SiLU(),nn.Linear(16,2,bias=False))
        nn.init.zeros_(self.adjust[-1].weight)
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
        return out[:,0]+.32*numerical[:,0],out[:,1],self.teacher(text).flatten()

def forward_rows(model,data,rows):
    rows=np.asarray(rows)
    _,first,slate,counts=np.unique(data.group[rows],return_index=True,return_inverse=True,return_counts=True)
    q=data.q[rows];single=q[first];inverse=slate
    if not np.array_equal(q,single[slate]):
        single=q;inverse=np.arange(len(rows))
    def ids(z):return torch.from_numpy(z.astype(np.int32))
    return model(ids(single),ids(data.t[rows]),torch.from_numpy(inverse),
                 torch.from_numpy(data.x[rows].astype(np.float32)),ids(data.cat[rows]),
                 torch.from_numpy(slate),torch.from_numpy(counts.astype(np.float32)))

def predict(model,data,ix,limit=4096):
    """Complete searches even if they do not fit the final partial batch."""
    model.eval()
    out=np.zeros((len(ix),2),np.float32)
    g=data.group[ix]
    ends=np.r_[np.flatnonzero(g[1:]!=g[:-1])+1,len(g)]
    assert len(ends)==len(np.unique(g))
    assert np.array_equal(ends-np.r_[0,ends[:-1]],np.bincount(data.group)[g[ends-1]])
    with torch.no_grad():
        i=0
        while i<len(ix):
            j=int(ends[np.searchsorted(ends,i+limit,side='right')-1]) if i+limit>=ends[0] else 0
            if j<=i:j=int(ends[np.searchsorted(ends,i,side='right')])
            p,h,_=forward_rows(model,data,ix[i:j])
            out[i:j]=torch.stack((p.sigmoid(),h.sigmoid()),1).numpy()
            i=j
    assert np.isfinite(out).all() and out.min()>0 and out.max()<=1
    return out
