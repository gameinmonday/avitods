"""Numerical checks of the competitor pools, singleton convention and order invariance."""
from v132.model import expanded,torch
from v130.train import ROOT,net
def run():
    torch.manual_seed(85011)
    base=net.expanded(73)
    profiles=[]
    for adaptive in [True,False]:
        torch.manual_seed(85011)
        model=expanded(73,adaptive)
        model.eval()
        base.eval()
        torch.manual_seed(88133)
        n=torch.tensor([1,2,7,20,35,50])
        g=torch.repeat_interleave(torch.arange(len(n)),n)
        hidden=torch.randn(len(g),40,requires_grad=True)
        pools,own=model.competition(hidden,g,n.float())
        weights=model.importance(hidden).clamp(-3.,3.).exp() if adaptive else torch.ones(len(g),4)
        direct=[]
        for i in range(len(g)):
            members=(g==g[i]);members[i]=False
            if members.any():
                w=weights[members,:,None]
                direct.append((w*own[members]).sum(0)/w.sum(0))
            else:direct.append(own[i])
        direct=torch.stack(direct)
        error=float((direct-pools).detach().abs().max())
        torch.testing.assert_close(direct,pools,atol=1e-5,rtol=1e-5)
        derivative=torch.autograd.grad(pools[3].sum(),hidden)[0]
        assert derivative[3].abs().max().item()<1e-6
        assert derivative[g!=g[3]].abs().max().item()==0
        perm=torch.randperm(len(g))
        other,_=model.competition(hidden[perm],g[perm],n.float())
        torch.testing.assert_close(other,pools[perm],atol=1e-5,rtol=1e-5)
        numerical=torch.randn(len(g),73)
        cat=torch.zeros(len(g),2,dtype=torch.long)
        query=torch.randint(1,20,(len(n),5,3))
        titles=torch.randint(1,20,(len(g),8,3))
        args=(query,titles,g,numerical,cat,g,n.float())
        with torch.no_grad():
            for a,b in zip(base(*args),model(*args)):torch.testing.assert_close(a,b,atol=0,rtol=0)
        profiles.append(dict(adaptive=adaptive,max_error=error,parameters=sum(p.numel() for p in model.parameters()),
               singleton_ok=True,permutation_ok=True,identity_initial=True,own_derivative=float(derivative[3].abs().max())))
    net.write(ROOT/'results_v132/check.json',profiles)
    print(profiles)
if __name__=='__main__':run()
