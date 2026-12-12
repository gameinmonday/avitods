"""303-parameter transfer model with exact conditional subset losses."""
from v239.material import np,TERMS,combine,expit
from v238.assign import assign
import torch
from torch import nn
SEEDS=[23911,23912,23913,23914,23915]
EPOCHS=16
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Linear(len(TERMS),10)
        self.head=nn.Linear(10,3,bias=False)
        self.opportunity=nn.Parameter(torch.zeros(3))
    def forward(self,x):
        return torch.tanh(self.head(torch.nn.functional.silu(self.encode(x))))
    def save(self):
        return {k:v.detach().numpy().tolist() for k,v in self.state_dict().items()}
    @classmethod
    def restore(cls,data):
        n=cls()
        n.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in data.items()})
        return n.eval()
def weights(data,draw):
    out={}
    for name,v in data.items():
        w=v['weight']*draw[v['group']]
        w=w/(w@v['count'].sum(1))
        out[name]=(w,np.repeat(w,v['sizes']))
    return out

def conditional(v,pred,w,joint):
    q,row=w
    if joint:
        act,mark=pred.T
        lo=act-np.logaddexp(0.,mark)
        lc=lo+mark
    else:
        lo=pred;lc=np.zeros_like(pred)
    po,pc,lz=assign(v['end'],lo,lc,counts=v['count'])
    oi=v['y']==1;ci=v['y']==3
    loss=float(q@lz-(row*oi)@lo-(row*ci)@lc)
    if joint:
        g=(po-oi)+(pc-ci)
        h=pc-ci-expit(mark)*g
        grad=np.column_stack([row*g,row*h])
    else:grad=row*(po-oi)
    assert np.isfinite(grad).all() and loss>=-1.e-8
    return loss,grad

def objective(net,data,w,transfer):
    # The partition normalizer and exact derivatives are computed in float64.
    # Autograd carries those derivatives through the small neural network.
    loss={}
    for label,rate in [('engaged',1.),('conversion',.06),('repeat',.08 if transfer else 0.)]:
        if not rate:continue
        v=data[label]
        f=net(torch.from_numpy(v['x']))
        prior=v['prior']
        joint=label=='engaged'
        if joint:
            shift=f[:,:2]*torch.tensor([.20,.50])
            estimate=prior+shift.detach().numpy()
        elif label=='conversion':
            shift=f[:,1]*.50
            estimate=prior[:,1]+shift.detach().numpy()
        else:
            shift=f[:,2]+torch.from_numpy(prior)@net.opportunity
            estimate=shift.detach().numpy().astype(float)
        val,g=conditional(v,estimate,w[label],joint)
        if joint:
            dev=shift.detach().numpy()
            penalty=np.array([.055,.006])
            g+=dev*penalty/len(dev)
            loss['penalty']=.5*float(penalty@np.mean(dev**2,axis=0))
        shift.backward(torch.from_numpy((g*rate).astype(np.float32)))
        loss[label]=val
    return loss
def fit(data,n,seed,transfer):
    torch.manual_seed(seed)
    net=Net()
    assert sum(x.numel() for x in net.parameters())==303
    draws=np.random.default_rng(seed).exponential(size=n)
    w=weights(data,draws)
    opt=torch.optim.AdamW(net.parameters(),lr=.025,weight_decay=.025)
    trace=[]
    for epoch in range(EPOCHS):
        opt.zero_grad(set_to_none=True)
        loss=objective(net,data,w,transfer)
        trace.append(loss)
        torch.nn.utils.clip_grad_norm_(net.parameters(),.5)
        opt.step()
    return dict(seed=seed,transfer=transfer,loss=trace,state=net.save())

def forecast(x,trained):
    out=np.empty((len(trained),len(x),3),np.float32)
    with torch.inference_mode():
        for k,r in enumerate(trained):
            net=Net.restore(r['state'])
            for start in range(0,len(x),65536):
                ids=slice(start,start+65536)
                out[k,ids]=net(torch.from_numpy(x[ids])).numpy()
    assert np.isfinite(out).all()
    return out
