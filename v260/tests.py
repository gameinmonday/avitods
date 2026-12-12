"""Verify the mask, permutation symmetry, and the gradient route."""
from v260.fit import Blocks,Transfer,loss,ROOT,torch,np,censor
from v216.missing import encode
from v203.data import fields
def check():
    torch.set_num_threads(1)
    torch.manual_seed(260)
    d=Blocks('train')
    x,t,s=fields('train')
    ix=np.flatnonzero((np.maximum.reduceat(x[:,8],d.starts)>0)&(d.day<3))[:180]
    v,rows=d.batch(ix)
    ok=v['ok'].numpy()
    keep=rows[ok]
    assert np.all(np.diff(keep)>0)
    cuts=np.random.default_rng(42).choice([0,24,48,72,96],size=len(ix))
    censor(v,rows,x[:,10],cuts)
    a=x[keep].copy()
    rem=(a[:,8]>0)&(a[:,10]<np.repeat(cuts,d.sizes[ix]))
    a[rem,8]=0.
    a[rem,10]=np.nan
    a[rem,45:47]=0.
    a[rem,47]=np.nan
    starts=np.cumsum(d.sizes[ix])-d.sizes[ix]
    a[:,48]=np.repeat(np.add.reduceat((a[:,8]>0).astype(float),starts)/d.sizes[ix],d.sizes[ix])
    vals=encode(a,t[keep],s[keep])
    np.testing.assert_array_equal(v['x'].numpy()[ok]*32,vals)
    print('mask',len(keep),rem.sum())
    v,rows=d.batch(ix[:14])
    net=Transfer('detached')
    net.eval()
    with torch.inference_mode():
        y=net(**v)[0]
        shuffle=torch.randperm(y.size(1))
        z={k:w if k in ['query','cat'] else w[:,shuffle] for k,w in v.items()}
        expected=y[:,shuffle]
        actual=net(**z)[0]
        torch.testing.assert_close(actual,expected,rtol=1.e-5,atol=2.e-6)
    net.train()
    out=net(**v)
    val,_=loss(out,torch.from_numpy(d.y[rows]).float(),v['ok'])
    out[0].mean().backward(retain_graph=True)
    assert net.encoder.word.weight.grad is None
    net.zero_grad(set_to_none=True)
    val.backward()
    assert net.encoder.word.weight.grad.abs().sum()>0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    print('ok',sum(p.numel() for p in net.parameters()))
if __name__=='__main__':check()
