"""Separate static long title copies from recurring textual templates with slot substitutions."""
from v41.template import observations,take,distinct,combine,Counts,SPEC as archive
from v42.returning import experiment,np,ROOT
OUT=ROOT/'results_v44/duplicate'
SPEC={'primary':'duplicate','basis':'V41 broad template effect was larger than batch-local effect, but unstable on D3. Separate exact descriptive repetitions from partly matched templates where numbers or words vary, and reduce effect for natural names.',
      'history_days':archive['history_days'],
      'rule':'Damped normalized support by other item IDs. Require three other titles for full weight. Less credit for the first four tokens, more for last four. Combine unique template families with exact copies. Historical snapshots are unique per category and listing.',
      'diagnostics':['Only exact titles','Only changing titles','Require at least two different types of signature support'],
      'gate':'D0 unchanged. D1–2 positive, both later dates positive, at least three positive D3 folds and positive weighted late and pooled.'}
def strength(h,t):
    n=len(t['cat']);out=np.zeros((n,4),dtype=np.float32)
    active=np.flatnonzero(t['sig'][:,0]!=0)
    if not len(active):return out
    t=take(t,active)
    index=np.searchsorted(h['item'],t['item']).clip(max=len(h['item'])-1)
    own=h['item'][index]==t['item']
    counts=[]
    for j in range(4):
        ok=h['sig'][:,j]!=0
        s=combine(h['sig'][ok,j],h['cat'][ok]);q=combine(t['sig'][:,j],t['cat'])
        c=Counts(s).get(q)-(own&(h['sig'][index,j]==t['sig'][:,j]))
        if j>0:c-=counts[0]
        counts.append(np.maximum(0.,c)*(t['sig'][:,j]!=0))
    supports=np.column_stack(counts)
    prior=np.array([4.,4.,9.,5.])
    dense=np.maximum(0.,supports-1)
    rate=dense/(prior+dense)
    exact=rate[:,0]
    varied=1.-np.prod(1.-rate[:,1:]*np.array([1.,.68,.93]),axis=1)
    both=exact*varied
    shared=np.sort(rate,axis=1)[:,-2]
    mix=.7*exact+.85*varied-.38*both
    damp=np.where(t['seen'],.35,1.)
    out[active]=-.125*np.column_stack([mix,exact,varied,shared])*damp[:,None]
    return out
def prepare(split):
    h=observations('train')
    t=h if split=='train' else observations('test')
    output=np.zeros((len(t['item']),4),np.float32)
    last=None
    for day in (range(1,5) if split=='train' else ['test']):
        ix=np.flatnonzero(t['day']==day) if split=='train' else np.arange(len(output))
        days=SPEC['history_days'][str(day)]
        if last!=days:snap=distinct(h,days);last=days
        output[ix]=strength(snap,take(t,ix))
    OUT.mkdir(parents=True,exist_ok=True)
    np.save(OUT/f'patterns_{split}.npy',output)
def variants(b,a,base):
    part='test' if b.d.name=='test' else 'train'
    p=OUT/f'patterns_{part}.npy'
    if not p.exists():prepare(part)
    vals=np.load(p,mmap_mode='r')[b.d.rows]
    return dict(zip(['duplicate','exact','varied','shared'],vals.T))
if __name__=='__main__':experiment('v44/duplicate.py',SPEC,variants,OUT)
