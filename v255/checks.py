"""Replay V248 after censoring. V255 archives have no item-view history fields."""
from v255.order import OUT,NAMES
from v255.features import features,read,national
from v255.rules import terms,order
from v250.masked import CUTS,evaluate

def factory(b,a,key,ix,small):
    stamp=key if key=='gap' else key[1]
    normal=national(stamp)[ix]
    archive=read(stamp)[ix]
    masks={}
    for cut in CUTS:
        v=a[ix,:11].copy()
        v[(v[:,8]>0)&(v[:,10]<cut),8]=0
        masks[cut]=terms(features(small,v,archive,normal))
    return lambda base,cut:order(small,base,masks[cut])
if __name__=='__main__':evaluate(OUT,NAMES,factory)
