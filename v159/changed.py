"""Test a contextual link across an apparent increment in anonymous category activity."""
from v151.context import ROOT,current,against,trial,np,pd,write,digest
from v20.recent import previous
OUT=ROOT/'results_v159/activity'
NAMES=['increment','recent','longer']
SPEC=dict(primary='increment',anchor='V150 both',source=digest(ROOT/'v20/recent.py'),
    hypothesis='V20 rejects neighbors with different historical counts. A small synchronous increase in category and overall activity may mean a linked display was missed.',
    rule='Look back to the closest strictly younger exposure to each item. Require at least three matching items with matching location, positive previous total views, increase by 1..5 in both total and category views, unviewed item, elapsed time 10s..1h coherent to 20s. Penalize unviewed repeats by up to .32 with attenuation for a nearly identical slate. Controls require category recency compatible with elapsed time or allow up to 6h. Shared context cannot establish common identity.',
    gate='Positive early, D3 3/5 parts, D4, late, all and weighted late and all relative to V150. Then contacts, stress and temporal gap.')
def edits(b,a):
    p,active,dt=previous(b,a)
    # previous() returns a predecessor pointer even when the mask is false. Independently check IDs and date.
    from v9.history_shift import keys
    part='test' if b.d.name=='test' else 'train'
    item=keys(part)[b.d.rows];g=b.d.group
    day=np.load(ROOT/f'cache/day_{part}.npy',mmap_mode='r')[b.d.rows]
    counts=a[:,7]-a[p,7]
    good=(item==item[p])&(day==day[p])&(g!=g[p])&(dt>=10)&(dt<=21600)&(a[:,4]==a[p,4])
    good&=(counts>=1)&(counts<=5)&(counts==a[:,9]-a[p,9])&(a[p,7]>0)&(a[:,8]==0)&(a[p,8]==0)
    assert not (active&good).any()
    j=np.flatnonzero(good)
    trusted=np.zeros(len(dt),bool)
    if len(j):
        j=j[np.lexsort((g[p[j]],g[j]))]
        starts=np.r_[0,1+np.flatnonzero((np.diff(g[p[j]])!=0)|(np.diff(g[j])!=0))]
        width=np.diff(np.r_[starts,len(j)])
        stable=(np.maximum.reduceat(dt[j],starts)-np.minimum.reduceat(dt[j],starts)<=20)&(width>=3)
        trusted[j]=np.repeat(stable,width)
    total=np.add.reduceat(trusted,b.starts,dtype=np.int32)
    penalty=-.32*trusted*np.repeat(np.interp(total/b.sizes,[.25,.80],[1.,0.]),b.sizes)
    short=penalty*(dt<=3600)
    return dict(increment=short,recent=short*(a[:,12]*3600<=dt+60),longer=penalty)
def score(b,a,z):
    base=current(b,a,z)[0]
    deltas=edits(b,a)
    c={k:dict(rows=int(np.count_nonzero(d)),slates=int(np.logical_or.reduceat(d!=0,b.starts).sum())) for k,d in deltas.items()}
    print(b.d.name,c,flush=True)
    write(OUT/f'coverage_{b.d.name}.json',c)
    return {k:base+d for k,d in deltas.items()}
if __name__=='__main__':
    trial('v159/changed.py',SPEC,OUT,score,NAMES)
    against(OUT,NAMES)
