"""Offer and revisit calibration. Formulas use only data available within the current impression."""
import numpy as np
from v19.bench import run,array,OUT

SPEC=dict(primary='joint',diagnostic_days=[0,1,2],validation_days=[3,4],variants='single contributions + joint',
          justification='Compare V15 conditional gain to empirical target/IDCG using days 0-2. Damp log observed / expected gains. No fitting on late days.',
          zero='Raw pctr exactly zero, 0 actions on 700 rows of eligible early queries of size >=5',
          batch='Time difference to the next closest listing in either direction and log(1+other listings posted within one hour).',
          revisit='Two or more prior views had materially higher observed gain than predicted.',
          price='Round prices and distance from the median viewed price, with a specific correction at exact equality.')
def components(a,shape):
    views=np.nan_to_num(a[:,8])
    dist=abs(a[:,14].astype(float))
    price=shape[:,4].clip(0,4)
    gap=np.nan_to_num(shape[:,0].astype(float),nan=20)
    density=np.nan_to_num(shape[:,2].astype(float))
    repeat=np.where(views>=2,.19+.095*np.log2(views.clip(2,8)/2),.025*(views>0))
    bulk=-.165*np.exp(-gap/1.1)-.085*np.maximum(density-.45,0).clip(0,2.4)-.04*shape[:,13]
    roundness=.024*(price.astype(float)-2)
    budget=np.nan_to_num(.114*np.exp(-dist/1.1)-.045-.085*(dist==0))
    no_pctr=-2.*(a[:,0]==0)
    return dict(bulk=bulk,revisit=repeat,roundness=roundness,budget=budget,zero=no_pctr)

def variants(b,base):
    parts=components(array(b),array(b,'offer_shape','v2/cache'))
    return {**{k:base+v for k,v in parts.items()},'joint':base+sum(parts.values())}
if __name__=='__main__':
    run(__file__,OUT/'offer',SPEC,variants)
