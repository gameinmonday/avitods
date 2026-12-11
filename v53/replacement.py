"""Relative vintage of another listing with equal title, category and quote."""
from v42.returning import np,ROOT,experiment,write
from v45.catalog import distinct,observe,take,combine,SPEC as catalog,variants as prior
from v46.protect import against45
OUT=ROOT/'results_v53/replacement'
SPEC={'primary':'replacement','history_days':catalog['history_days'],
 'idea':'A different listing in an archived title and price family can be much newer or older than the current listing. Prefer the newest relative to past copies rather than merely looking at absolute age. Ignore within two days of posting and listings already viewed. Never use the current item in its own references.',
 'rule':'Approximate publication by observation day minus item age. For each other ID with the same long title, price and category score +/-1 if two full days apart, else 0. Shrink signed difference with three neutral observations. Controls isolate upward and downward effects.',
 'gate':'Early, last two dates separately, pooled, shifted pooled and shifted late positive, 3+ D3 folds.'}
def book(part):
    obs=observe(part)
    obs['published']=obs['day'].astype(float)-np.load(ROOT/f'cache/X_{part}.npy',mmap_mode='r')[:,2]
    return obs
def key(obs):
    return combine(combine(obs['sig'][:,0],obs['cat']),obs['price'].view('uint64'))
def effect(h,t):
    out=np.zeros(len(t['item']))
    act=lambda x: (x['sig'][:,0]>0)&(x['price']>0)&np.isfinite(x['published'])
    active=np.flatnonzero(act(t)&~t['seen']);t=take(t,active);h=take(h,act(h))
    if not len(h['item']) or not len(active):return out
    def records(o,dt):
        return np.rec.fromarrays((key(o),o['published']+dt),names='key,epoch')
    old=np.sort(records(h,0))
    q=key(t)
    pos=np.searchsorted(h['item'],t['item']).clip(max=len(h['item'])-1)
    self_=(h['item'][pos]==t['item'])&(key(h)[pos]==q)
    before,after=[np.searchsorted(old.key,q,side=s) for s in ('left','right')]
    earlier=np.searchsorted(old,records(t,-2))-before-(self_&(h['published'][pos]<t['published']-2))
    later=after-np.searchsorted(old,records(t,2),side='right')-(self_&(h['published'][pos]>t['published']+2))
    n=after-before-self_
    assert (earlier>=0).all() and (later>=0).all() and (earlier+later<=n).all()
    out[active]=.115*(earlier-later)/(3.+n)
    return out
def build(part):
    h=book('train');t=h if part=='train' else book(part)
    v=np.zeros(len(t['item']));last=None;coverage={}
    for day in (range(1,5) if part=='train' else ['test']):
        days=SPEC['history_days'][str(day)]
        if days!=last:snap=distinct(h,days);last=days
        idx=np.flatnonzero(t['day']==day) if part=='train' else np.arange(len(v))
        x=effect(snap,take(t,idx));v[idx]=x
        coverage[str(day)]={'newer':int((x>0).sum()),'older':int((x<0).sum())}
    OUT.mkdir(exist_ok=True,parents=True)
    np.save(OUT/f'{part}.npy',v);write(OUT/f'{part}.json',coverage)
def variants(b,a,base):
    part='test' if b.d.name=='test' else 'train'
    if not (OUT/f'{part}.npy').is_file():build(part)
    v=np.load(OUT/f'{part}.npy',mmap_mode='r')[b.d.rows]
    z=prior(b,a,base)['catalog']
    return dict(replacement=z+v,newer=z+v.clip(min=0.),older=z+v.clip(max=0.))
if __name__=='__main__':
    experiment('v53/replacement.py',SPEC,variants,OUT)
    against45(OUT,['replacement','newer','older'])
    build('test')
