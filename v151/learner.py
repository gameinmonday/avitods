"""An accessory scorer conditioned on title grammar, lexical coverage and query statistics."""
import torch
from torch import nn
from v151.context import ROOT,trial,write,digest,np,pd,current,against
from v146.fit import training,SPEC as PREVIOUS
from v19.bench import array
OUT=ROOT/'results_v151/accessory'
NAMES=['context','linear','narrow']
SPEC=dict(primary='context',anchor='V150 both',base=digest(ROOT/'v151/context.py'),schedule=PREVIOUS['schedule'],
  hypothesis='A title can mention the product in genitive because it sells a related item. A small neural correction should infer whether this is a substitute using features of competing titles, token coverage and price.',
  rule='Apply bounded residual exclusively to genitive and prepositional candidates with direct heads and no prior views. Neural 17->8->1, tanh, linear control. Full-slate conditional log likelihood inside the first 16 weighted by target/IDCG and frozen V150 logits times .55. L2 to initialize near zero. Three fixed seeds averaged, no early stopping. Narrow control predicts only for genitive alternatives.',
  gate='Need positive D2,D3 with 3/5 parts,D4,all,late and reweighted all/late vs V150. Review contacts and stress before export. Reused dates.')
SEEDS=[15111,15113,15117]
def design(b,a,base,role,code):
    def frac(x):
        return np.repeat(np.add.reduceat(x,b.starts,dtype=float)/b.sizes,b.sizes)
    heads=frac(role==1)
    active=(heads>0)&(role>=2)&(a[:,8]==0)
    t=array(b,'text');ix=np.flatnonzero(active)
    def filled(x):
        return np.nan_to_num(x,nan=0.,posinf=1.,neginf=-1.).clip(-1.,1.)
    parts=[role==2,role==3,role==4,code==1,code>=2,code==3,heads,frac(role>=2),
            (a[:,16]-.5)*2,a[:,25]/2,t[:,2]/4,t[:,3]/8,t[:,9],t[:,10],t[:,14],t[:,17],base/3]
    x=np.zeros((len(a),18),np.float32)
    x[ix,0]=1
    for j,col in enumerate(parts):x[ix,j+1]=filled(np.asarray(col)[ix])
    return active,x
class Net(nn.Module):
    def __init__(self,linear):
        super().__init__()
        self.hidden=nn.Identity() if linear else nn.Sequential(nn.Linear(17,8),nn.Tanh())
        self.last=nn.Linear(17 if linear else 8,1)
        nn.init.zeros_(self.last.weight);nn.init.zeros_(self.last.bias)
    def forward(self,x):
        return .35*torch.tanh(self.last(self.hidden(x)).flatten())
def fit(history,linear,seed):
    torch.manual_seed(seed)
    model=Net(linear)
    init=[p.detach().clone() for p in model.parameters()]
    x,y,width=map(np.concatenate,zip(*history))
    # Only active positions have a variable logit. All other positions contribute a constant denominator.
    ix=np.flatnonzero(x[:,1]>0)
    g=np.repeat(np.arange(len(width)),width)
    offset=np.cumsum(width)-width
    mass=np.add.reduceat(y,offset)
    w=np.exp(.55*x[:,0]);den=np.add.reduceat(w,offset)
    keep=(mass[g[ix]]>0)
    ix=ix[keep];old,inv=np.unique(g[ix],return_inverse=True)
    def f(v):return torch.as_tensor(v,dtype=torch.float32)
    tt=f(x[ix,2:]);ratio=f(w[ix]/den[g[ix]])
    total=f(mass[old]);truth=f(y[ix]);idx=torch.from_numpy(inv)
    opt=torch.optim.Adam(model.parameters(),lr=.025)
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        diff=.55*model(tt)
        den=total.new_zeros(len(total)).index_add_(0,idx,ratio*torch.expm1(diff))
        loss=total@torch.log1p(den)-truth@diff
        norm=sum((p-q).square().sum() for p,q in zip(model.parameters(),init))
        (loss+1.5*norm).backward()
        opt.step()
    return model.eval(),dict(training_slates=int(len(total)),positions=int(len(ix)),loss_change=float(loss.detach()),parameters=sum(p.numel() for p in model.parameters()))
class Fit:
    def __init__(self):self.history=[]
    def models(self,day):
        prior=SPEC['schedule'][day]
        meta={};nets={}
        for key,linear in [('context',False),('linear',True)]:
            nets[key]=[];meta[key]=[]
            for seed in SEEDS[:1 if linear else 3]:
                if prior:
                    model,info=fit([self.history[k] for k in prior],linear,seed)
                    nets[key].append(model);meta[key].append(info)
        if day=='test':
            torch.save({k:[net.state_dict() for net in models] for k,models in nets.items()},OUT/'test.pt')
        write(OUT/f'fit_{day}.json',dict(days=prior,nets=meta))
        return nets
    def __call__(self,b,a,z):
        base,role,code,x=current(b,a,z)
        active,features=design(b,a,base,role,code)
        values=torch.from_numpy(features[active,1:])
        scores={};nets=self.models(b.d.name)
        with torch.no_grad():
            for key,models in nets.items():
                d=np.zeros(len(base))
                if models:d[active]=torch.stack([model(values) for model in models]).mean(0).numpy()
                scores[key]=base+d
        scores['narrow']=np.where(role>=3,scores['context'],base)
        self.history.append(training(b,base,features,16))
        return scores
if __name__=='__main__':
    torch.set_num_threads(1)
    model=Fit()
    trial('v151/learner.py',SPEC,OUT,model,NAMES)
    model.models('test')
    against(OUT,NAMES)
