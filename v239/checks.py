"""Recompute V238 and V239 on paired V225 masks. Only history-free network outputs are cached."""
from v239.study import (OUT,NAMES,load,subset,inputs,forecast,forecasts,proposal,priors,
                        decompose,evidence,context,apply,assess,np,torch)
from v233.masked import evaluate,compact
from time import perf_counter
def run():
    torch.set_num_threads(1)
    def factory(b,a,key,ix,small):
        gap=key=='gap'
        duration=1 if gap else 3
        model=load(duration)
        parent=subset(duration)
        hp=forecasts(b,gap)[:,ix,:]
        obs=a[ix].copy()
        x=inputs(small,obs)
        nets={k:forecast(x,model[k]) for k in ['multi','control']}
        del x
        cached=[];total=[]
        start=perf_counter()
        def score(sub,z,s,h,y):
            v=proposal(sub,z,s,h,parent)
            multi=assess(sub,s,v,h,y['multi'])
            baseline=assess(sub,s,v,h,y['control'])['joint']
            prior=priors(sub,s,h)
            t=decompose(sub,s,prior,context(sub,h),model['table'],y['multi'])
            ev=evidence(sub,s,t,prior,y['multi'])
            decisive=apply(sub,s,ev,'decisive')[0]
            return dict(joint=multi['joint'],control=baseline,affirm=multi['affirm'],decisive=decisive)
        def pred(base,cut):
            hidden=(obs[:,8]>0)&(obs[:,10]<cut)
            if not cached:
                assert not hidden.any() and cut==0
                first=score(small,obs,base,hp,nets)
                cached.extend([base.copy(),first])
                return first
            change=np.logical_or.reduceat((base!=cached[0])|hidden,small.starts)
            target={k:v.copy() for k,v in cached[1].items()}
            if np.any(change):
                sub,rows=compact(small,change)
                a=obs[rows].copy()
                a[hidden[rows],8]=0.
                out=score(sub,a,base[rows],hp[:,rows],{k:v[:,rows] for k,v in nets.items()})
                for k,v in out.items():target[k][rows]=v
            total.append(int(change.sum()))
            if len(total)==2:
                full=obs.copy();full[hidden,8]=0.
                # Concealed history cannot change the network inputs, but does
                # change V225 and V238. Verify both claims independently.
                np.testing.assert_array_equal(inputs(small,full),inputs(small,obs))
                reference=score(small,full,base,hp,nets)
                for k in NAMES:np.testing.assert_array_equal(target[k],reference[k])
            if len(total)%15==0:print(key,len(total),np.mean(total),perf_counter()-start,flush=True)
            return target
        return pred
    evaluate(OUT,NAMES,factory)
if __name__=='__main__':run()
