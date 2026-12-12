"""Location-specific price ranks and the matched local price index."""
import numpy as np
from v255.market import FIELDS,read
from v240.build import read as national

def center(b,values,use):
    # Median local premium across item types represented in this display.
    # Require at least three matched price ratios for a market-level estimate.
    n=np.add.reduceat(use.astype(int),b.starts)
    order=np.lexsort((np.where(use,values,np.inf),b.d.group))
    v=values[order]
    lo=b.starts+np.maximum(0,(n-1)//2)
    hi=b.starts+n//2
    m=np.where(n>=3,.5*(v[lo]+v[hi]),0.)
    return np.repeat(m,b.sizes),np.repeat(n,b.sizes)

def features(b,a,local,all_regions):
    v={k:local[:,i].astype(float) for i,k in enumerate(FIELDS)}
    n=all_regions[:,0].astype(float)
    ref=all_regions[:,8].astype(float)
    typical=all_regions[:,9].astype(float)
    price=all_regions[:,10].astype(float)
    strength=all_regions[:,16].astype(float)
    value=np.log(np.maximum(1.,np.nan_to_num(a[:,1].astype(float))))
    usable=(a[:,1]>0)&(a[:,8]==0)
    enough=(v['n']>=5)
    matched=enough&(n>=5)
    local_value=v['value']
    deviation=v['value_dev']
    ratio=local_value-ref
    index,cover=center(b,ratio,matched)
    adjusted=ratio-index
    cheap=v['value_pct']<=.25
    dear=v['value_pct']>=.75
    strong=v['center_pct']>=.75
    fast=strength>=.75
    basic=(price<=.25).astype(float)-(price>=.75)
    quartiles=cheap.astype(float)-dear
    return dict(**v,price=price,strength=strength,enough=enough,matched=matched,usable=usable,
        gap=value-local_value,premium=ratio,post=adjusted,postgap=value-ref-index,cover=cover,
        market=index,normalized=(value-local_value)/(.2+deviation),
        relative=(value-ref)/(.2+typical)-(value-local_value)/(.2+deviation),
        cheap=cheap,dear=dear,strong=strong,fast=fast,basic=basic,quartiles=quartiles,
        base=fast*basic,here=strong*quartiles,more=price-v['value_pct'],
        interest=v['center_pct']-strength,mass=v['n']/np.maximum(1.,n),
        uncommon=v['average']>all_regions[:,3].astype(float))

def observations(key,b,a):
    return features(b,a,read(key),national(key))

def diagnostics(v):
    ok=v['usable']
    enough=ok&v['enough']
    matched=ok&v['matched']
    clean=matched&(v['maximum']>=.7)&(v['value_dev']<.5)
    local=v['quartiles']
    narrow=v['strong']
    low=v['cheap'];high=v['dear']
    yield 'support','indicator',ok,dict(any=v['n']>=1,few=(v['n']>0)&~v['enough'],
         enough=v['enough'],many=v['n']>=12,matched=v['matched'])
    yield 'market','flag',enough,dict(cheap=low,expensive=high,typical=~(high|low),
         cheap_active=low&narrow,expensive_active=high&narrow,cheap_quiet=low&~narrow,
         expensive_quiet=high&~narrow,strong=narrow,verylow=v['gap']< -1.,
         veryhigh=v['gap']>1.,exact=v['equal']>0,others=v['query']==0,
         repeat=v['query']>=.5,scarce=v['n']<10,dominant=v['n']>=20,
         reliable=(v['average']>=.6)&(v['value_dev']<.4))
    z=dict(rank=v['value_pct'],price=v['gap'].clip(-2,2),z=v['normalized'].clip(-3,3),
           distance=abs(v['gap']).clip(0,2),premium=v['premium'].clip(-1,1),
           matched=v['post'].clip(-1,1),relative=v['relative'].clip(-3,3),
           market=v['market'].clip(-1,1),aligned=v['postgap'].clip(-2,2),
           local=local,here=v['here'],base=v['base'],replace=v['here']-v['base'],
           rank_shift=v['more'],vote_shift=local-v['basic'],interest=v['interest'],
           count=np.log1p(v['n']),maximum=v['maximum'],fraction=v['mass'].clip(0,1.),
           quality=v['average'],spread=v['value_dev'].clip(0,2),query=v['query'],
           improving=v['fast']*(local-v['basic']),strong=v['strong']*v['more'],
           mismatch=(local*v['basic']<0)*local,local_only=local*(v['basic']==0),
           strong_local=local*v['fast'],strong_global=v['basic']*narrow)
    for name,pop in [('matched',matched),('clean',clean),('other',matched&~clean)]:
        yield name,'slope',pop,z
