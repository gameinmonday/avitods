"""Sensitivity test with masked upstream scores and item-view fields; V6 heads fixed."""
from v237.exchange import OUT,forecasts,forecasts_for_pairs,variants,pair_swaps,fit
from v237.model import history
from v233.masked import evaluate
NAMES=['mean','strict']
def run():
    data=[history(k) for k in range(3)]
    fits={1:fit(data[:1]),3:fit(data)}
    def factory(b,a,key,ix,small):
        gap=key=='gap'
        model=fits[1 if gap else 3]
        hp=forecasts(b,gap)[:,ix,:]
        obs=a[ix].copy()
        def pred(base,cut):
            x=obs.copy()
            hide=(x[:,8]>0)&(x[:,10]<cut)
            x[hide,8]=0
            t=forecasts_for_pairs(small,x,base,hp,model)
            merit=variants(t)
            return {k:pair_swaps(small,base,t,merit[k],1,9)[0] for k in NAMES}
        return pred
    evaluate(OUT,NAMES,factory)
if __name__=='__main__':run()
