"""Frozen V255 changes to the first ten positions of V248."""
import numpy as np
from v246.directions import order
NAMES=['repeated','pinned','high_market','index','active']

def terms(v):
    ok=v['usable']&v['enough']
    low=ok&v['cheap']&v['strong']
    repeated=low&v['matched']&(v['base']>0)
    high=low&v['matched']&(v['post']>0.)
    index=-.10*np.tanh(v['post'])*(v['matched']&ok)
    return dict(repeated=(-.10*repeated,1,10),pinned=(-.10*repeated,2,10),
        high_market=(-.10*high,1,10),index=(index,2,10),active=(-.10*low,1,10))

def predict(b,s,v):
    return order(b,s,terms(v))
