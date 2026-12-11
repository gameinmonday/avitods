"""Out-of-day neural mixing of orthogonal expert disagreements with normalized multi-action utility."""
import torch
from torch import nn
from evaluate import PreparedNDCG,standardize_by_query
from v61.age import experiment,ROOT,write,np,against59
from v59.rediscovery import signal
from v19.bench import array
from v8.data import COMPONENTS
from v9.fusion import tiny_scores
from v20.recent import previous
torch.set_num_threads(1)
OUT=ROOT/'results_v65/router'
CONTEXT=['n','pctr_level','pctr_spread','pctr_cv','log_price_sd','age_sd','query_words','query_coverage','title_closeness','views','item_views','category_views','earlier_share','archive_share','disagreement']
EXPERTS=list(COMPONENTS)+['tiny']
SPEC={'primary':'router','features':CONTEXT,'experts':EXPERTS,
 'architecture':'One gate per search. 15 -> 8 tanh -> 9 logit shifts. Softmax around frozen per-query prior weights. 209 parameters. Candidate expert signals stripped of projection onto V59 before learning any weight shifts.',
 'objective':'Cross-entropy on within-slate normalized gain target/IDCG with 0.65 fixed inverse temperature on unaltered V59 and residuals. L2 penalty on shifts. No labels from day d-1 or later.',
 'training':{'schedule':{'0':[],'1':[],'2':[0],'3':[0,1],'4':[0,1,2],'test':[0,1,2,3,4]},'passes':30,'lr':.034,'seed':65029,'weight_decay':.08,'logit_cost':.0018,'clip':.14,'scale':.30},
 'controls':'Context-free shifts trained on same data, and only the conditional difference between the two routers. All settings fixed before evaluation.',
 'gate':'D2, D3 (>=3 folds), D4, overall and V11 late and overall all positive versus V59.'}
def inputs(b,a,v,bonus):
    starts=b.starts;d=b.d
    def mean(x):return np.add.reduceat(x.astype(float),starts)/b.sizes
    def sd(x):return np.sqrt(np.maximum(0.,mean(x**2)-mean(x)**2))
    text=array(b,'text')
    context=array(b,'context')
    _,matches,_=previous(b,a)
    X=np.column_stack((d.z,standardize_by_query(d.group,tiny_scores(d))))
    anchor=standardize_by_query(d.group,v)
    proj=np.add.reduceat(X*anchor[:,None],starts,axis=0)/b.sizes[:,None]
    X-=anchor[:,None]*np.repeat(proj,b.sizes,axis=0)
    share=d.share[d.config[starts]]
    w=d.v2_weights[d.config[starts]]
    prior=np.column_stack((.99*(1-share[:,None])*w,.99*share,np.full(len(w),.01)))
    lp=np.log(prior.clip(min=.001))
    center=np.column_stack((np.log1p(b.sizes),mean(a[:,0]),sd(a[:,0]),sd(a[:,0])/(.02+mean(a[:,0])),
        sd(np.log1p(a[:,1])),sd(np.log1p(a[:,2])),np.log1p(text[starts,2]),mean(text[:,12]),mean(context[:,7]),
        np.log1p(a[starts,7]),np.sqrt(mean(a[:,8]>0)),np.log1p(mean(a[:,9])),np.sqrt(mean(matches)),np.sqrt(mean(bonus>0)),mean(np.std(X,axis=1))))
    data=[torch.tensor(np.nan_to_num(x,nan=0.),dtype=torch.float32) for x in (center,lp,X,v)]
    return (*data,torch.as_tensor(np.repeat(np.arange(len(starts)),b.sizes),dtype=torch.long))
def active(b,values):
    center,prior,x,v,g=values
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    select=(m.ideal>0)&(b.sizes>=2)
    n=b.sizes[select];mask=np.repeat(select,b.sizes)
    q=np.repeat(np.arange(len(n)),n)
    gain=b.d.y[mask]/m.ideal[select][q]
    return (center[select],prior[select],x[mask],v[mask],torch.as_tensor(q),torch.as_tensor(gain,dtype=torch.float32))
class Gate(nn.Module):
    def __init__(self,dynamic):
        super().__init__()
        self.dynamic=dynamic
        self.net=nn.Sequential(nn.Linear(len(CONTEXT),8),nn.Tanh(),nn.Linear(8,len(EXPERTS)))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,data):
        c,p,x,_,g=data[:5]
        z=((c-self.mu)/self.sigma).clip(-3,3)
        s=self.net(z if self.dynamic else z*0)
        w=torch.softmax(p+s,dim=1)-torch.softmax(p,dim=1)
        return (w[g]*x).sum(1),s,w
def fit(history,data,dynamic):
    opt=SPEC['training']
    torch.manual_seed(opt['seed'])
    net=Gate(dynamic)
    c=torch.cat([d[0] for d in history])
    net.mu=c.mean(0);net.sigma=c.std(0).clamp_min(.015)
    adam=torch.optim.AdamW(net.parameters(),lr=opt['lr'],weight_decay=opt['weight_decay'])
    for epoch in range(opt['passes']):
        adam.zero_grad()
        for part in history:
            _,_,_,v,g,y=part
            diff,shift,_=net(part)
            raw=.65*(v+diff)
            logz=torch.zeros(len(shift)).index_add_(0,g,torch.exp(raw)).log()
            loss=(y*(logz[g]-raw)).sum()/len(shift)+opt['logit_cost']*shift.square().mean()
            (loss/len(history)).backward()
        adam.step()
    with torch.no_grad():
        x,_,w=net(data)
    assert torch.isfinite(x).all()
    return x.numpy().astype(float),dict(parameters=sum(p.numel() for p in net.parameters()),average=w.mean(0).tolist(),std=w.std(0).tolist(),rms=float(x.square().mean().sqrt()))
class Router:
    def __init__(self):self.days={}
    def __call__(self,b,a,base,v):
        allowed=SPEC['training']['schedule'][b.d.name]
        opt=SPEC['training']
        bonus=signal(b,a)['affordable']
        v=v+bonus
        data=inputs(b,a,v,bonus)
        out=dict(router=v,constant=v,interaction=v)
        if allowed:
            h=[self.days[d] for d in allowed]
            adaptive,meta=fit(h,data,True);constant,flat=fit(h,data,False)
            write(OUT/f'gate_{b.d.name}.json',dict(dynamic=meta,constant=flat))
            for k,u in zip(out,[adaptive,constant,adaptive-constant]):
                out[k]=v+np.clip(opt['scale']*u,-opt['clip'],opt['clip'])
            print('day',b.d.name,'rms',meta['rms'],flat['rms'],flush=True)
        if b.d.name!='test':self.days[int(b.d.name)]=active(b,data)
        return out
if __name__=='__main__':
    experiment('v65/router.py',SPEC,Router(),OUT)
    against59(OUT,['router','constant','interaction'])
