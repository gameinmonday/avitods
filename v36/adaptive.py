"""A constrained neural recalibration of three existing supply and viewing signals."""
import torch
from torch import nn
from scipy.optimize import minimize
import numpy as np
import pandas as pd
from evaluate import PreparedNDCG
from v33.exposure import ROOT,write,digest,reference,Boundary,array,signals,baseline,frame,compare30
from v19.offer import components
torch.set_num_threads(1)
OUT=ROOT/'results_v36/adaptive'
SPEC={'primary':'adaptive','control':'constant','base':'V30',
 'inputs':['age','age rank','price rank','distance to user price','user is known','history count','category views','degree of specialization','last category view hours','last item view hours','item views','pCTR rank','V15','list size','pCTR relative spread','time to neighbor','time density','time-price collision','title similarity','relative price gap','coverage'],
 'layers':[21,8,3], 'signals':['bulk','revisit','fresh'],'seeds':[3607,3608,3609],
 'target':'Normalized linear gains within each query. Softmax score scale first fit as log-linear nuisance from search length, relative pCTR spread and mean pCTR. Then optimize query cross entropy with model residual damped by L2 on predicted signal contributions, upweight by sqrt query odds.',
 'design':'Only change three additive corrections, by at most 45 percent. Residual exactly zero outside existing support. Constant control learned in the identical likelihood; scale is ignored at prediction. D0 and D1 unchanged.',
 'epochs':12,'batch':256,'lr':.006,'l2':.12,'deployment':.50,
 'schedule':{'0':[],'1':[],'2':[0],'3':[0,1],'4':[0,1,2],'test':[0,1,2,3,4]},
 'gate':'Check both late dates vs V30, at least 3/5 folds, positive shifted late and pooled, consistency across D2–4 before considering release. No checkpoint selection.'}

def inputs(b,a):
    shape=array(b,'offer_shape','v2/cache')
    parts=components(a,shape)
    f=signals(a)['fresh']
    s=np.column_stack([parts['bulk'],parts['revisit'],f])
    ii=np.flatnonzero(np.max(abs(s),axis=1)>1e-6)
    z=a[ii]
    t=shape[ii]
    v=b.predict(.25)[0][ii]
    x=[np.log1p(z[:,2])/3.-1,z[:,28]-.5,z[:,23]-.5,np.abs(z[:,14]),z[:,5],np.log1p(z[:,7])/3.-1,np.log1p(z[:,9])/2.-1,z[:,11],
       np.exp(-z[:,12]/48),np.exp(-z[:,10]/48),np.log1p(z[:,8]),z[:,16]-.5,v/2,np.log1p(z[:,15])/2.-1.5,
       z[:,20]/(.01+z[:,19]),t[:,0]/2.,t[:,2],t[:,13],array(b,'context')[ii,7],t[:,10],array(b,'text')[ii,11]]
    x=np.nan_to_num(np.column_stack(x),nan=0.).clip(-3,3).astype('float32')
    assert x.shape[1]==len(SPEC['inputs'])
    return ii,x,s[ii].astype('float32')

class Model(nn.Module):
    def __init__(self,scalar=False):
        super().__init__()
        self.constant=scalar
        if scalar:self.bias=nn.Parameter(torch.zeros(3))
        else:
            self.mlp=nn.Sequential(nn.Linear(21,8),nn.Tanh(),nn.Linear(8,3))
            nn.init.zeros_(self.mlp[2].weight);nn.init.zeros_(self.mlp[2].bias)
    def forward(self,x):
        return .9*torch.tanh(self.bias if self.constant else self.mlp(x))

def sample(b,a,v,pack,ref):
    ii,x,sgn=pack
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    keep=(m.ideal>0)&(b.sizes>=2)
    act=np.repeat(keep,b.sizes)
    pos=np.cumsum(act)-1
    selected=act[ii]
    nq=b.sizes[keep]
    z=a[b.starts[keep]]
    ctx=np.column_stack([np.ones(len(nq)),np.log(nq/35),np.log((z[:,20]+.007)/(.02+z[:,19])),z[:,19]*5])
    w=ref.set_index('query_index').loc[m.group_ids[keep],'pooled_odds'].to_numpy().clip(.2,5.)**.5
    gain=b.d.y[act]/np.repeat(m.ideal[keep],nq)
    return nq,v[act],gain,w,ctx,pos[ii[selected]],x[selected],sgn[selected]

def training(history):
    lens,sv,yg,w,ctx,idx,x,signals=map(list,zip(*history))
    idx=np.concatenate([j+k for j,k in zip(idx,np.r_[0,np.cumsum([len(s) for s in sv])[:-1]])])
    n,v,y,w,ctx,x,signs=[np.concatenate(column) for column in (lens,sv,yg,w,ctx,x,signals)]
    starts=np.cumsum(n)-n
    mass=np.add.reduceat(y,starts)
    w=w/w.mean()
    def loss(c):
        scale=np.exp(np.clip(ctx@c,-2,1))
        logits=v*np.repeat(scale,n)
        val=np.exp(logits)
        norm=np.add.reduceat(val,starts)
        cost=w@(mass*np.log(norm)-np.add.reduceat(logits*y,starts))+10*(c@c)
        grad=ctx.T@(w*(mass*np.add.reduceat(logits*val,starts)/norm-np.add.reduceat(logits*y,starts))*((ctx@c)>-2)*((ctx@c)<1))+20*c
        return cost,grad
    fit=minimize(loss,np.zeros(ctx.shape[1]),method='L-BFGS-B',jac=True)
    if not fit.success:raise ValueError(fit.message)
    temp=np.exp(np.clip(ctx@fit.x,-2,1))
    group=np.repeat(np.arange(len(n)),n)
    q=group[idx];sizes=np.bincount(q,minlength=len(n));lo=np.cumsum(sizes)-sizes
    active=np.flatnonzero(sizes>0)
    base=v*np.repeat(temp,n)
    static=np.exp(base);static[idx]=0
    offset=np.add.reduceat(static,starts)
    tensors=[x,signs,base[idx],y[idx],w,temp,mass,offset]
    return sizes,lo,active,[torch.tensor(t,dtype=torch.float32) for t in tensors],fit.x.tolist()

def fit(args,seed,scalar):
    sizes,lo,active,inputs,_=args
    x,s,v,y,w,temp,mass,offset=inputs
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=Model(scalar)
    opt=torch.optim.AdamW(model.parameters(),lr=SPEC['lr'],weight_decay=.02)
    for _ in range(SPEC['epochs']):
        seq=rng.permutation(active)
        for start in range(0,len(seq),SPEC['batch']):
            take=seq[start:start+SPEC['batch']]
            count=sizes[take];nq=len(count)
            rows=np.arange(count.sum())+np.repeat(lo[take]-(np.cumsum(count)-count),count)
            q=torch.from_numpy(np.repeat(np.arange(nq),count))
            changes=model(x[rows])*s[rows]
            shift=temp[take][q]*changes.sum(1)
            denom=offset[take]+torch.zeros(nq).index_add_(0,q,torch.exp(v[rows]+shift))
            obj=(w[take]*mass[take]*torch.log(denom)).sum()-(y[rows]*shift*w[take][q]).sum()
            loss=(obj+SPEC['l2']*changes.square().sum())/nq
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    return model.eval()
def models(history,tag):
    args=training(history)
    trained=[fit(args,seed,False) for seed in SPEC['seeds']]
    control=fit(args,SPEC['seeds'][0],True)
    state=dict(models=[m.state_dict() for m in trained],control=control.state_dict(),temperature=args[4])
    torch.save(state,OUT/f'{tag}.pt')
    write(OUT/f'{tag}.json',dict(training_days=len(history),parameters=sum(p.numel() for p in trained[0].parameters()),
          nuisance=args[4],constant=(.5*control(torch.zeros((1,21)))).detach().tolist(),sha256=digest(OUT/f'{tag}.pt')))
    return trained,control
@torch.no_grad()
def outputs(pack,trained,control,n):
    ii,x,s=pack
    tx=torch.tensor(x)
    def change(mods):
        value=sum(m(tx) for m in mods).numpy()/len(mods)
        delta=np.zeros(n)
        delta[ii]=(value*s).sum(axis=1)*SPEC['deployment']
        return delta
    return dict(adaptive=change(trained),constant=change([control]))
def main():
    write(OUT/'choice.json',{**SPEC,'sha256':digest(ROOT/'v36/adaptive.py')})
    ref=reference();history=[];frames=[]
    for d in range(5):
        b=Boundary(d,labels=True)
        a,v=baseline(b)
        pack=inputs(b,a)
        source=[history[j] for j in SPEC['schedule'][str(d)]]
        updates=outputs(pack,*models(source,f'day{d}'),len(v)) if source else dict(adaptive=0.,constant=0.)
        history.append(sample(b,a,v,pack,ref))
        f=frame(b,dict(v30=v,**{k:v+s for k,s in updates.items()}),ref)
        print('day',d,len(pack[0]),float((f.adaptive-f.v30).mean()),flush=True)
        frames.append(f)
        del a,b,pack
    compare30(pd.concat(frames,ignore_index=True),list(updates),OUT)
    models(history,'full')
if __name__=='__main__':main()
