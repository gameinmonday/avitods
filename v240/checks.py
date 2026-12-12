"""Matched V225-archive history censoring with the V240 membership constraint."""
import sys
from v240.order import OUT,NAMES,read,changes,order
from v233.masked import CUTS,evaluate
def factory(b,a,key,ix,small):
    x=read('gap' if key=='gap' else key[1])[ix]
    masks={}
    for cut in CUTS:
        v=a[ix,:11].copy()
        v[(v[:,8]>0)&(v[:,10]<cut),8]=0
        masks[cut]=changes(v,x)
    return lambda base,h:order(small,base,masks[h])
if __name__=='__main__':evaluate(OUT,NAMES,factory,sys.argv[1:] or ['gap','d3','d4'])
