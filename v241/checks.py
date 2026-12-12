"""Reevaluate V240 proposals per mask, preserving V183's fixed V6 forecasts."""
from v241.guard import OUT,NAMES,forecasts,variants,changes,read,proposals
from v241.compare import masked
from v233.masked import CUTS

def factory(b,a,key,ix,small):
    hp=forecasts(b,key=='gap')[:,ix]
    x=read('gap' if key=='gap' else key[1])[ix]
    terms={}
    for cut in CUTS:
        v=a[ix,:11].copy()
        v[(v[:,8]>0)&(v[:,10]<cut),8]=0
        terms[cut]=changes(v,x)['demand']
    def predict(base,cut):
        p=proposals(small,base,terms[cut])
        return variants(p,hp)[0]
    return predict
if __name__=='__main__':masked(OUT,NAMES,factory)
