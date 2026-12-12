"""Conservative extra discounts for V209 on witnessed two-edge paths."""
from v219.early import graph,has,np

def terms(x):
    return dict(burst=has(x,'burst'),cheap=has(x,'burst','cheaper'),
        fan=has(x,'near_fan'),narrow=has(x,'narrow'),cheapnarrow=has(x,'narrow','cheaper'),
        chain=has(x,'chain'),cheapchain=has(x,'chain','cheaper'))
def shifts(x,unseen):
    t=terms(x)
    burst=.20*t['burst']+.10*t['cheap']
    fan=.30*t['fan']
    core=.20*t['narrow']+.10*t['cheapnarrow']
    chain=.25*t['chain']+.10*t['cheapchain']
    # Preserve the largest corroborated penalty when multiple motifs overlap.
    triad=np.maximum(fan,core)
    supported=np.maximum(triad,chain)
    return {k:-v*unseen for k,v in dict(batch=burst,fan=fan,triad=triad,path=chain,supported=supported).items()}
def offsets(b,a,gap=False):
    return shifts(graph(b,gap),a[:,8]==0)
