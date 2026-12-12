"""Directed co-posting hypotheses fixed using D0–2 diagnostics."""
import numpy as np
from v204.fit import BASIS
from v204.early import proxy
def masks(x):
    # Stored logits use units of 0.05, with 60 for zero. "many" is >=2
    # corroborating rivals in the same time band, not just two unrelated maxima.
    def near(key,t=1.5):return x[:,:2,BASIS.index(key)].max(1)>=round(20*(3+t))
    duplicate=near('identical',0.)
    dense=x[:,:,BASIS.index('many')].max(1)>=110
    one=near('any')
    corroborated=near('many')
    pressure=near('equal')|near('cheapnew')
    return dict(duplicate=duplicate,dense=dense,one=one,corroborated=corroborated,pressure=pressure,
       pressure_extra=pressure&~duplicate,only_proxy=one&~duplicate,only_copy=duplicate&~one,
       undercut=near('cheapnew'),equal=near('equal'),copy_under=duplicate&near('cheaper',0.),
       copy_over=duplicate&near('dearer',0.),copy_equal=duplicate&near('equal',0.),
       stale=near('newer'),recent=near('older'),stale_extra=near('newer')&~duplicate)
def plans(m,unseen):
    # All caps smaller than or equal to V183's 0.4 penalty on fixed-price triplets.
    def delta(x):return -np.minimum(.4,x)*unseen
    d,p,c=m['duplicate'],m['pressure'],m['corroborated']
    return dict(copy=delta(.3*d),dense=delta(.3*m['dense']),proxy=delta(.2*m['one']+.15*c),
       pressure=delta(.3*p),series=delta(.3*d+.2*p+.15*c),
       directed=delta(.2*d+.1*m['copy_under']+.15*m['undercut']+.15*m['stale']+.15*c))
def offsets(b,a,gap=False):
    return plans(masks(proxy(b,gap)),a[:,8]==0)
