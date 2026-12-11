"""Find repeat impressions hidden by intervening unrelated slates, with within-slate corroboration."""
from v72.category import experiment,ROOT,write,np,compare,baseline
from v20.recent import previous,correction
from v21.fatigue import additions
from v9.history_shift import keys
OUT=ROOT/'results_v80/occlusion'
NAMES=['supported','adjacent','extended']
SPEC={'primary':'supported',
 'hypothesis':'An unrelated intermediate search can obscure the earlier impression in V21. Search within comparable contexts first and only then take the most recent strictly earlier occurrence. This is a repeated impression proxy and does not identify the buyer.',
 'selection':'Exact day, item, search location, positive number of 7-day views, category views, median and item view count. Include only previously unviewed items. Require a strictly positive interval of 2s to one hour and 2 other listings with same previous search and time gap to within 20s. Only correct listings missed by V20.',
 'scale':'Apply V21 at 75 percent to new supported matches alone. Controls drop the support criterion, or add up to 4h of further history at reduced weight.',
 'gate':'D0-2 pooled, D3 (3/5 folds), D4, raw and shifted late and all positive vs V67.'}
def candidate(b,a):
    part='test' if b.d.name=='test' else 'train'
    g=b.d.group
    day=np.load(ROOT/f'cache/day_{part}.npy',mmap_mode='r')[b.d.rows]
    item=keys(part)[b.d.rows]
    idx=np.flatnonzero((a[:,7]>0)&(a[:,8]==0))
    age=a[:,2].astype(float)
    key=[day,item,a[:,4],a[:,7],a[:,9],np.nan_to_num(a[:,13])]
    k=idx[np.lexsort(tuple([age[idx]]+[x[idx] for x in key]))]
    sep=np.r_[True,np.diff(age[k])!=0]
    for c in key:sep[1:] |= c[k[1:]]!=c[k[:-1]]
    last=np.maximum.accumulate(np.where(sep,np.arange(len(k)),0))-1
    p=np.arange(len(age))
    p[k]=k[np.maximum(0,last)]
    dt=(age-age[p])*86400
    good=(dt>=2)&(dt<=14400)
    for c in key:good &= c==c[p]
    assert (g[good]!=g[p[good]]).all()
    i=np.flatnonzero(good)
    j=i[np.lexsort((g[p[i]],g[i]))]
    start=np.r_[0,np.flatnonzero((np.diff(g[j])!=0)|(np.diff(g[p[j]])!=0))+1]
    cnt=np.diff(np.r_[start,len(j)])
    enough=(cnt>=3)&(np.maximum.reduceat(dt[j],start)-np.minimum.reduceat(dt[j],start)<=20.)
    ok=np.zeros(len(age),bool);ok[j]=np.repeat(enough,cnt)
    return p,dt,good,ok
def variants(b,a,base,v):
    z,_=baseline(b,a,base,v)
    orig,old,elapsed=previous(b,a)
    p,dt,good,trusted=candidate(b,a)
    out={'v67':z}
    coverage={}
    for k,m in zip(NAMES,[trusted&(dt<3600),good&(dt<3600),trusted]):
        m=m&~old
        prev=np.where(m,p,orig);valid=old|m
        lag=np.where(m,dt,elapsed)
        raw=correction(b,a,prev,valid,lag)
        weight=additions(a,prev,valid,raw)[2]
        change=.75*m*weight*np.exp(-np.maximum(0,lag-3600)/3600)
        out[k]=z+change
        coverage[k]=dict(rows=int(np.count_nonzero(change)),slates=int(np.count_nonzero(np.logical_or.reduceat(change!=0,b.starts))))
    write(OUT/f'coverage_{b.d.name}.json',coverage)
    return out
if __name__=='__main__':
    experiment('v80/occlusion.py',SPEC,variants,OUT)
    compare(OUT,NAMES)
