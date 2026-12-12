"""Combine return-after-gap evidence and Russian prepositional government."""
import numpy as np
NAMES=['licensed','strict','purpose']
def text_delta(b,a,role,code):
    assert role.shape==code.shape==(len(a),)
    direct=np.repeat(np.logical_or.reduceat(role==1,b.starts),b.sizes)
    baseline=-.14*(direct&(role==2)&~(a[:,8]>0))
    return dict(licensed=baseline*(code>=1),strict=baseline,purpose=baseline*(code>=2))
