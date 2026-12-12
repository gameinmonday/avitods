"""Reapply the two complementary corrections after censoring recent item views."""
import sys
from v201.sequence import OUT,NAMES,signals,candidates,codes
from v200.evaluate import evaluate,CUTS
def pipeline(b,a,key,ix,small):
    x=codes()[small.d.rows]
    effects={}
    for horizon in CUTS:
        v=a[ix].copy()
        v[(v[:,8]>0)&(v[:,10]<horizon),8]=0
        effects[horizon]=signals(small,v,x)
    return lambda base,h:candidates(small,base,effects[h])
if __name__=='__main__':evaluate(OUT,NAMES,pipeline,sys.argv[1:] or ['gap','d3','d4'])
