"""Finite-difference checks of the conditional partition and both neural outputs."""
from v239.model import np,conditional,weights,Net,torch,objective
def run():
    rng=np.random.default_rng(239)
    torch.manual_seed(239)
    torch.set_num_threads(1)
    sizes=np.array([5,3,7,5],np.int32)
    n=int(sizes.sum())
    data={}
    for task in ['engaged','conversion','repeat']:
        joint=task=='engaged'
        y=rng.choice([0,1,3] if joint else [0,1],size=n)
        end=sizes.cumsum();starts=end-sizes
        count=np.column_stack([np.add.reduceat((y==k).astype(int),starts) for k in (1,3)])
        x=rng.normal(size=(n,26)).astype(np.float32)
        prior=rng.normal(size=(n,3 if task=='repeat' else 2)).astype(np.float32 if task=='repeat' else np.float64)
        data[task]=dict(group=np.arange(len(sizes)),sizes=sizes,end=end,y=y,count=count,x=x,prior=prior,weight=rng.uniform(size=len(sizes)))
    w=weights(data,np.ones(len(sizes)))
    for task,v in data.items():
        joint=task=='engaged'
        pred=rng.normal(size=(n,2) if joint else n)
        val,g=conditional(v,pred,w[task],joint)
        for _ in range(10):
            delta=rng.normal(size=g.shape)
            f=lambda p:conditional(v,p,w[task],joint)[0]
            slope=(f(pred+delta*1.e-5)-f(pred-delta*1.e-5))/(2.e-5)
            np.testing.assert_allclose(slope,np.sum(g*delta),atol=2.e-10,rtol=0.)
    net=Net()
    def loss():
        d=objective(net,data,w,True)
        return d['engaged']+.06*d['conversion']+.08*d['repeat']+d['penalty']
    loss()
    params=list(net.parameters())
    grads=[p.grad.clone() for p in params]
    for _ in range(6):
        d=[torch.randn_like(p) for p in params]
        derivative=sum(float((v*g).sum()) for v,g in zip(d,grads))
        def evaluate(z):
            with torch.no_grad():
                for p,u in zip(params,d):p.add_(z*u)
            val=loss()
            with torch.no_grad():
                for p,u in zip(params,d):p.sub_(z*u)
            return val
        numeric=(evaluate(.0005)-evaluate(-.0005))/.001
        np.testing.assert_allclose(derivative,numeric,atol=8.e-5,rtol=0.)
    print('30 conditional and 6 whole-network directional derivatives passed.')
if __name__=='__main__':run()
