"""Price-scarcity corrections after masking item views with the common V183 replay."""
from v196.scarcity import np,changes,OUT,NAMES
from v200.evaluate import evaluate,CUTS

def factory(b,a,key,ix,small):
    cached={}
    for cut in CUTS:
        t=a[ix,:14].copy()
        t[(t[:,8]>0)&(t[:,10]<cut),8]=0
        cached[cut]=changes(small,t)
    return lambda v,cut:{k:v+d for k,d in cached[cut].items()}

if __name__=='__main__':evaluate(OUT,NAMES,factory)
