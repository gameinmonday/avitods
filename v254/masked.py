"""Recompute the nine transformed fields and the ranking after view censoring."""
from v253.fit import load,SEEDS
from v254.rescore import load as damaged
from v254.stability import OUT,np,pd,vote,zscore
from v250.masked import evaluate,CUTS

NAMES=['random']


def values(b,a,key,ix,small):
    day=int(b.d.name)
    h=1 if key=='gap' else 3
    full=np.stack([load(None,'augment',seed,day,h) for seed in SEEDS]).astype(float)
    out={}
    for cut in CUTS:
        t=full.copy()
        if cut:
            active=np.repeat(np.logical_or.reduceat((a[:,8]>0)&(a[:,10]<cut),b.starts),b.sizes)
            for i,seed in enumerate(SEEDS):
                t[i,active]=damaged(seed,h,day,cut)
        out[cut]=np.stack([.04*zscore(small,x) for x in t[:,ix].mean(2)])
    return out


def factory(b,a,key,ix,small):
    f=values(b,a,key,ix,small)
    return lambda s,h:dict(random=vote(small,s,f[h],2))


if __name__=='__main__':
    evaluate(OUT,NAMES,factory)
