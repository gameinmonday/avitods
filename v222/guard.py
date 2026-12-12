"""Allow a position exchange only with robust support from separate network fits."""
import numpy as np
from v203.check import zscore

def evidence(b,scores):
    assert len(scores)==7
    return .04*np.stack([zscore(b,x) for x in scores])

def vote(b,s,net,minimum=6):
    # Odd-even transposition sort. Each exchange improves the mean blend
    # and beats the incumbent pair in at least 'minimum' of the seven fits.
    # Do not let an uncertain pair cross by jumping over a third item.
    order=np.lexsort((b.d.item,-s,b.d.group))
    mean=net.mean(0)+s
    cur=order.copy()
    for phase in range(7):
        pos=np.arange(3+phase%2,9,2)
        r,c=np.nonzero(pos[None,:]+1<b.sizes[:,None])
        j=b.starts[r]+pos[c]
        left=cur[j];right=cur[j+1]
        use=mean[right]>mean[left]
        if minimum:
            left=left[use];right=right[use];j=j[use]
            use=((s[None,right]+net[:,right])>(s[None,left]+net[:,left])).sum(axis=0)>=minimum
        j=j[use]
        cur[j],cur[j+1]=cur[j+1],cur[j].copy()
    out=np.empty_like(s)
    out[cur]=s[order]
    return out
