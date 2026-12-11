"""Compare listing appearances in distinct search locations on previous dates."""
from v42.returning import ROOT,np,write,experiment
from v41.template import combine,Counts
from v9.history_shift import keys
from v45.catalog import variants as prior,SPEC as inventory
from v46.protect import against45
OUT=ROOT/'results_v58/reach'
SPEC={'primary':'reach','observation':'Location is constant within searches, and 169129 training listings appear with multiple codes. A location code cannot be taken as the seller address.',
      'hypothesis':'An item seen previously only at different locations may be less accessible than a repeatedly local result. Count distinct locations instead of impressions to avoid inflation from repeat queries.',
      'schedule':inventory['history_days'],'scope':'Calendar-previous training searches. One occurrence per item and location; no current-day impressions, no actions or past model scores.',
      'gate':'Positive early aggregate, day 3 (>=3/5), day 4, unweighted and shifted late and overall.'}
def data(part):
    x=np.load(ROOT/f'cache/X_{part}.npy',mmap_mode='r')
    key=keys(part)
    return (key,combine(key,x[:,4]),np.load(ROOT/f'cache/day_{part}.npy',mmap_mode='r'))
def build(part):
    h=data('train');t=h if part=='train' else data(part)
    n=len(t[0]);z=np.zeros((n,2),np.int16);last=None;coverage={}
    for day in (range(1,5) if part=='train' else ['test']):
        dates=SPEC['schedule'][str(day)]
        if dates!=last:
            ix=np.flatnonzero(np.isin(h[2],dates))
            k,idx=np.unique(h[1][ix],return_index=True)
            by_item=Counts(h[0][ix[idx]])
            last=dates
        j=np.flatnonzero(t[2]==day) if part=='train' else np.arange(n)
        count=by_item.get(t[0][j])
        match=k[np.searchsorted(k,t[1][j]).clip(max=len(k)-1)]==t[1][j]
        z[j,0]=count-match
        z[j,1]=match
        assert (count>=match).all()
        coverage[str(day)]={'rows':len(j),'has_record':int((count>0).sum()),'elsewhere_only':int(((count>0)&~match).sum()),'local_only':int(((count==1)&match).sum()),'several_elsewhere':int((z[j,0]>1).sum())}
    OUT.mkdir(exist_ok=True,parents=True)
    np.save(OUT/f'{part}.npy',z);write(OUT/f'coverage_{part}.json',coverage)
def components(part,idx,seen):
    if not (OUT/f'{part}.npy').is_file():build(part)
    out,local=np.load(OUT/f'{part}.npy',mmap_mode='r')[idx].T.astype(float)
    discount=np.where(seen,.35,1.)
    remote=-.12*discount*np.sqrt(out/(out+3.))*(1.-.65*local)
    near=.072*discount*local/(out+1.)
    return dict(reach=remote+near,elsewhere=remote,local=near)
def variants(b,a,base):
    z=prior(b,a,base)['catalog']
    delta=components('test' if b.d.name=='test' else 'train',b.d.rows,a[:,8]>0)
    return {k:z+x for k,x in delta.items()}
if __name__=='__main__':
    experiment('v58/reach.py',SPEC,variants,OUT)
    against45(OUT,['reach','elsewhere','local'])
    build('test')
