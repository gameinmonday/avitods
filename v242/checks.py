"""Censored V225 comparisons with V240 and subsampled peer corrections."""
from v242.order import OUT,NAMES,order
from v242.early import full,read,compact,ensemble
from v241.compare import masked
from v233.masked import CUTS

def factory(b,a,key,ix,small):
    stamp=key if key=='gap' else key[1]
    normal=compact(full(stamp)[ix])
    halves=read(stamp)[ix]
    masks={}
    for cut in CUTS:
        v=a[ix,:11].copy()
        v[(v[:,8]>0)&(v[:,10]<cut),8]=0
        terms=ensemble(v,normal,halves)
        masks[cut]={k:.1*terms[k] for k in NAMES}
    return lambda base,cut:order(small,base,masks[cut])
if __name__=='__main__':masked(OUT,NAMES,factory)
