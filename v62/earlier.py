"""Extend inventory discovery to strictly earlier impressions in another context on the same date."""
from v61.age import experiment,ROOT,write,np,against59,keys
from v59.rediscovery import signal
OUT=ROOT/'results_v62/earlier'
SPEC={'primary':'earlier','scope':'Same-day same listing; earlier item_age_days in a different search location. Use only data available up to this impression. Treat equal ages as simultaneous and require a gap of 30 seconds. Never read another list score or current-day outcome.',
 'rationale':'The most recent training day may be more informative than older history. V59 discovery signal missing for some previously shown items, especially after the train/test gap. An earlier observation with different location is more distinct from the same-context V21 repeats.',
 'controls':'A second context criterion uses a different user_views_7d count including within location. Another control requires an hour gap. Apply the V59 shape to items without prior date evidence.',
 'acceptance':'Positive early and both late days vs V59, D3 >=3/5, positive weighted late and pooled.'}
def earliest(ids,days,age,context):
    ix=np.lexsort((age,ids,days))
    i,d,c,t=[v[ix] for v in (ids,days,context,age)]
    start=np.flatnonzero(np.r_[True,(i[1:]!=i[:-1])|(d[1:]!=d[:-1])])
    lengths=np.diff(np.r_[start,len(i)])
    first=np.repeat(start,lengths)
    unequal=c!=c[first]
    alt=np.minimum.reduceat(np.where(unequal,t,np.inf),start)
    earlier=np.where(unequal,t[first],np.repeat(alt,lengths))
    delay=np.zeros(len(ix));delay[ix]=(t-earlier)*86400.
    return np.maximum(delay,0.)
def variants(b,a,base,v):
    part='test' if b.d.name=='test' else 'train'
    days=np.load(ROOT/f'cache/day_{part}.npy',mmap_mode='r')[b.d.rows]
    items=keys(part)[b.d.rows]
    gap=earliest(items,days,a[:,2].astype(float),a[:,4])
    other=earliest(items,days,a[:,2].astype(float),np.nan_to_num(a[:,7],nan=-1))
    historical=signal(b,a)['affordable']
    scale=np.interp(a[:,23],[0,.2,.5,.75,1],[1.42,1.38,1.,.38,.4])
    offer=.085*scale*(historical==0)*(a[:,8]==0)
    s=v+historical
    mask=[gap>30,(gap>30)|(other>30),gap>3600]
    names=['earlier','other_context','hour']
    write(OUT/f'coverage_{b.d.name}.json',{k:int(np.count_nonzero(offer*x)) for k,x in zip(names,mask)})
    return {k:s+offer*x for k,x in zip(names,mask)}
def verify():
    i=np.array([1,1,1,1,1,2,1,2,1]);d=np.array([0,0,0,0,0,0,0,0,1])
    a=np.array([4,1,3,1,4,0,5,3,9]);c=np.array([1,1,2,1,2,3,3,3,3])
    out=earliest(i,d,a,c)/86400
    np.testing.assert_array_equal(out,[1,0,2,0,3,0,4,0,0])
if __name__=='__main__':
    verify()
    experiment('v62/earlier.py',SPEC,variants,OUT)
    against59(OUT,['earlier','other_context','hour'])
