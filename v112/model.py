"""Factor normalized gains into engagement, contact chance and class-specific utilities."""
import numpy as np
import torch
from torch import nn
from v6.tiny import TinyRanker

class FactorNet(TinyRanker):
    def __init__(self,feature_count):
        initial_state=torch.random.get_rng_state()
        super().__init__(feature_count)
        self.adjust=nn.Sequential(nn.Linear(80,16),nn.SiLU(),nn.Linear(16,2,bias=False))
        # Copy V109 logits for engagement and click utility. Warm start extra logits at their intercepts.
        self.outputs=nn.Linear(40,4)
        self.direct=nn.Linear(feature_count,4,bias=False)
        self.adjust[-1]=nn.Linear(16,4,bias=False)
        from v109.train import expanded
        torch.random.set_rng_state(initial_state)
        initial=expanded(feature_count).state_dict()
        with torch.no_grad():
            for k,value in self.state_dict().items():
                base=initial[k]
                if base.shape==value.shape:value.copy_(base)
                else:
                    value.zero_()
                    value[:2]=base
            self.outputs.bias[1:]=torch.tensor([0.,-3.6,1.25])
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
        return out[:,0]+.32*numerical[:,0],out[:,1],out[:,2],out[:,3],self.teacher(text).flatten()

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
    out=np.zeros((len(ix),4),np.float32)
    g=data.group[ix]
    ends=np.r_[np.flatnonzero(g[1:]!=g[:-1])+1,len(g)]
    assert len(ends)==len(np.unique(g))
    assert np.array_equal(ends-np.r_[0,ends[:-1]],np.bincount(data.group)[g[ends-1]])
    with torch.no_grad():
        i=0
        while i<len(ix):
            j=int(ends[np.searchsorted(ends,i+limit,side='right')-1]) if i+limit>=ends[0] else 0
            if j<=i:j=int(ends[np.searchsorted(ends,i,side='right')])
            p,h1,c,h3,_=forward_rows(model,data,ix[i:j])
            out[i:j]=torch.stack((p.sigmoid(),h1.sigmoid(),c.sigmoid(),h3.sigmoid()),1).numpy()
            i=j
    assert np.isfinite(out).all() and out.min()>0 and out.max()<=1
    return out

def scores(probs):
    p,h1,c,h3=np.asarray(probs,dtype=float).T
    return dict(utility=p*((1-c)*h1+c*h3),open_gain=p*(1-c)*h1,contact_gain=p*c*h3,expected=p*(1+2*c),act=p)
