"""Bayesian excess of exact prices shared by other listings with short and numeric titles."""
import json
from v42.returning import np,pd,ROOT,experiment
from v45.catalog import variants as catalog,observe,take,distinct,combine,Counts
from v41.template import SPEC as archive
from v46.protect import against45
OUT=ROOT/'results_v48/short'
SPEC={'primary':'short','prior':'V45 only uses long descriptive titles. In shorter titles repeated prices could be common because prices are round or the same product naturally costs the same amount. Downweight high-frequency prices and short generic phrases. Require other exact title and price matches.',
 'history_days':archive['history_days'],'support':'Normalized exact title key from shared unsupervised token cache. Exclude listings already covered by V45, and require at least two tokens. Lower weight for two-word titles and for viewed items. Estimate background frequency per category/price, leave out same item ID.',
 'control':'Single copy of non-round price only; confirm with at least two distinct historical copies.',
 'gate':'D1-2 pooled positive, both D3 and D4 individually positive, D3 >=3/5 and V11 late positive versus V45.'}
def snapshot(part):
    data=observe(part)
    data['short']=np.load(ROOT/f'nn_cache/{part}_title.npy',mmap_mode='r')
    data['length']=np.load(ROOT/f'cache/text_{part}.npy',mmap_mode='r')[:,3]
    return data
def corrections(h,t):
    out=np.zeros((len(t['item']),3),np.float32)
    active=np.flatnonzero((t['sig'][:,0]==0)&(t['length']>=2)&(t['price']>=20.))
    if not len(active):return out
    t=take(t,active)
    hk=combine(h['short'],h['cat']);tk=combine(t['short'],t['cat'])
    j=np.searchsorted(h['item'],t['item']).clip(max=len(h['item'])-1)
    own=h['item'][j]==t['item']
    same=own&(hk[j]==tk)
    price_match=own&(h['price'][j]==t['price'])
    hp=h['price'].view('uint64');tp=t['price'].view('uint64')
    n=Counts(hk).get(tk)-same
    m=Counts(combine(hk,hp)).get(combine(tk,tp))-(same&price_match)
    total=Counts(h['cat']).get(t['cat'])-own
    background=Counts(combine(h['cat'],hp)).get(combine(t['cat'],tp))-price_match
    p=(background+3.)/(total+30.)
    expected=n*p
    advantage=np.clip((m-expected)/np.sqrt(1+expected),0.,12.)
    precision=(m+1.)/(n+1.)
    rare=np.clip(-np.log10(p)/3.,.1,1.)
    length=np.clip((t['length']-1)/3.,.25,1.)
    scale=length*np.where(t['seen'],.35,1.)*(.5+.5*rare)
    score=-.14*advantage/(advantage+2)*np.sqrt(precision)*scale
    odd=(t['price']%10!=0)&(t['price']%10!=9)
    out[active]=np.column_stack([score,score*odd,score*(m>=2)])
    return out
def prepare(part):
    h=snapshot('train');t=h if part=='train' else snapshot(part)
    pred=np.zeros((len(t['item']),3),np.float32)
    last=None
    for day in (range(1,5) if part=='train' else ['test']):
        sel=np.flatnonzero(t['day']==day) if part=='train' else np.arange(len(pred))
        days=SPEC['history_days'][str(day)]
        if last!=days:snap=distinct(h,days);last=days
        pred[sel]=corrections(snap,take(t,sel))
    OUT.mkdir(parents=True,exist_ok=True);np.save(OUT/f'{part}.npy',pred)
def variants(b,a,base):
    split='test' if b.d.name=='test' else 'train'
    path=OUT/f'{split}.npy'
    if not path.exists():prepare(split)
    main=catalog(b,a,base)['catalog']
    return {k:main.astype(float)+x for k,x in zip(['short','unusual','confirmed'],np.load(path,mmap_mode='r')[b.d.rows].T)}
if __name__=='__main__':
    experiment('v48/short.py',SPEC,variants,OUT)
    against45(OUT,['short','unusual','confirmed'])
