"""Long title copies corroborated by another price quote for the same exact offer."""
import numpy as np
from v41.template import observations,distinct,take,Counts,combine,SPEC as archive
from v42.returning import experiment,ROOT
OUT=ROOT/'results_v45/catalog'
SPEC={'primary':'catalog','motivation':'A common natural product name can be shared by a wide range of individual offers. Reused long titles pointing to a repeated identical price, and extreme cheap bait relative to other copies, may be stronger indications of a catalogue.',
      'history_days':archive['history_days'],'units':'Distinct other item IDs in the same category from earlier dates. First day unchanged. Store no identifiers in the report.',
      'variants':'Unchanged advertised price versus mean historical log price and number of exact price matches. Use shorter penalty at very low sample size and reduce for known exact-item interest. Separate control for cheaper compatible alternatives.',
      'acceptance':'Early, D3 (>=3/5), D4, and weighted pooled/late positive.'}
def observe(part):
    book=observations(part)
    a=np.load(ROOT/f'cache/X_{part}.npy',mmap_mode='r')
    book['price']=a[:,1].astype(np.float64)
    return book
def effects(h,t):
    out=np.zeros((len(t['item']),3),np.float32)
    active=np.flatnonzero((t['sig'][:,0]!=0)&(t['price']>0))
    if not len(active):return out
    h=take(h,(h['sig'][:,0]!=0)&(h['price']>0))
    t=take(t,active)
    key=combine(h['sig'][:,0],h['cat']);q=combine(t['sig'][:,0],t['cat'])
    ix=np.searchsorted(h['item'],t['item']).clip(max=len(h['item'])-1)
    own=(h['item'][ix]==t['item'])&(key[ix]==q)
    n=Counts(key).get(q)-own
    price=combine(key,h['price'].view('uint64'))
    match=Counts(price).get(combine(q,t['price'].view('uint64')))-(own&(h['price'][ix]==t['price']))
    # Compare to the geometric mean, explicitly leaving out the candidate itself.
    keys,code=np.unique(key,return_inverse=True)
    j=np.searchsorted(keys,q).clip(max=len(keys)-1)
    sums=np.bincount(code,weights=np.log(h['price']))[j]-own*np.log(h['price'][ix])
    distance=np.log(t['price'])-sums/np.maximum(1,n)
    size=n/(n+6.)
    excess=(match/(match+3.))**.7
    typical=size*np.exp(-abs(distance)/.32)
    bait=size*np.clip((-distance-1.)/.85,0,1)
    discount=size*np.exp(-((distance+.45)/.45)**2)-.65*typical
    damp=np.where(t['seen'],.3,1.)
    out[active]=np.column_stack([-.115*excess-.045*typical-.18*bait,-.14*excess,.12*discount-.15*bait])*damp[:,None]
    return out
def prepare(part):
    h=observe('train');t=h if part=='train' else observe(part)
    pred=np.zeros((len(t['cat']),3),np.float32)
    last=None
    for day in (range(1,5) if part=='train' else ['test']):
        sel=np.flatnonzero(t['day']==day) if part=='train' else np.arange(len(pred))
        days=SPEC['history_days'][str(day)]
        if last!=days:snap=distinct(h,days);last=days
        pred[sel]=effects(snap,take(t,sel))
    assert np.isfinite(pred).all()
    OUT.mkdir(parents=True,exist_ok=True);np.save(OUT/f'{part}.npy',pred)
def variants(b,a,base):
    part='test' if b.d.name=='test' else 'train'
    path=OUT/f'{part}.npy'
    if not path.exists():prepare(part)
    return dict(zip(['catalog','same_quote','bargain'],np.load(path,mmap_mode='r')[b.d.rows].T))
if __name__=='__main__':experiment('v45/catalog.py',SPEC,variants,OUT)
