"""Recompute the posterior policy under V225 history perturbations. V6 remains fixed."""
from v238.slate import OUT,fit,history,forecasts,context,inputs,components,contrasts,report,np,write
from v233.masked import evaluate,compact
import json
from time import perf_counter

def score(b,a,s,h,m):
    x=inputs(b,a,s,h)
    t=components(b,x,context(b,h),m)
    return next(v for k,v in contrasts(b,s,t,x,h,m) if k=='posterior')

def run():
    data=[history(k) for k in range(3)]
    trained={1:fit(data[:1]),3:fit(data)}
    del data
    for k,m in trained.items():
        assert report(m)==json.loads((OUT/f'model_{k}.json').read_text())
    def factory(b,a,key,ix,small):
        gap=key=='gap'
        model=trained[1 if gap else 3]
        hp=forecasts(b,gap)[:,ix,:]
        obs=a[ix].copy()
        cached=[];num=[]
        start=perf_counter()
        def pred(base,cut):
            hide=(obs[:,8]>0)&(obs[:,10]<cut)
            if not cached:
                assert not hide.any() and cut==0
                x=score(small,obs,base,hp,model)
                cached.extend([base.copy(),x.copy()])
                return {'posterior':x}
            change=np.logical_or.reduceat((base!=cached[0])|hide,small.starts)
            target=cached[1].copy()
            if np.any(change):
                sub,rows=compact(small,change)
                a=obs[rows].copy()
                a[hide[rows],8]=0.
                target[rows]=score(sub,a,base[rows],hp[:,rows],model)
            num.append(int(change.sum()))
            if len(num)==2:
                full=obs.copy();full[hide,8]=0
                np.testing.assert_array_equal(target,score(small,full,base,hp,model))
            if len(num)%10==0:print(key,len(num),np.mean(num),perf_counter()-start,flush=True)
            return {'posterior':target}
        return pred
    evaluate(OUT,['posterior'],factory)
if __name__=='__main__':run()
