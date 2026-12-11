"""Out-of-date, out-of-item affinity between search locations via shared catalogues."""
from scipy.sparse import csr_matrix
from v72.category import experiment,ROOT,write,np,compare,baseline
from v59.rediscovery import SPEC as past
from v9.history_shift import keys
OUT=ROOT/'results_v78/market'
NAMES=['related','reach','isolated']
SPEC={'primary':'related','schedule':past['schedule'],
 'idea':'V59 recognizes listings previously seen at other search locations. Split those locations by how often their distinct listing catalogues overlapped on earlier dates. This estimates audience overlap, not physical distance.',
 'fit':'Binary listing x search-location incidence from the training archive only. Ignore items shown at more than 10 locations. Use observed overlap vs expectation from marginal rates for pairs of distinct locations. Subtract candidate item from both marginals and intersection and total before lookup. Shrink by 5 common items. Ignore the exact location of the current search.',
 'rule':'Average bounded lift over external locations. Apply +/-0.075 to unseen items. Controls invert the effect and keep only negative effects.',
 'gate':'D1-2 pooled, D3 (>=3/5 folds), D4, all and late raw and shifted positive vs V67.'}
def graph(x,loc,t,target):
    locset,k=np.unique(loc,return_inverse=True)
    tloc=np.searchsorted(locset,target).clip(max=len(locset)-1)
    item,j=np.unique(x,return_inverse=True)
    mat=csr_matrix((np.ones(len(j),dtype='int32'),(j,k)),shape=(len(item),len(locset)))
    mat.data.fill(1)
    degree=np.diff(mat.indptr)
    ix=np.searchsorted(item,t).clip(max=len(item)-1)
    valid=(degree[ix]<=10)&(item[ix]==t)&(locset[tloc]==target)
    a=mat[degree<=10]
    co=(a.T@a).toarray()
    h=np.diag(co)
    out=np.zeros(len(t)); support=out.copy(); own=np.zeros(len(t),bool)
    for o in range(10):
        i=np.flatnonzero(valid&(degree[ix]>o))
        own[i]|=tloc[i]==mat.indices[mat.indptr[ix[i]]+o]
    for o in range(10):
        i=np.flatnonzero(valid&(degree[ix]>o))
        r=mat.indices[mat.indptr[ix[i]]+o]
        mask=tloc[i]!=r
        i=i[mask];r=r[mask];l=tloc[i]
        overlap=co[l,r]-own[i]
        expected=(h[l].astype(float)-own[i])*(h[r]-1)/max(1,a.shape[0]-1)
        assert (overlap>=0).all() and (expected>=0).all()
        # Saturated signed lift with 5 pseudo-counts on each side.
        out[i]+=(overlap-expected)/(overlap+expected+10.)
        support[i]+=1
    return out/np.maximum(1,support)
def variants(b,a,base,v):
    z,_=baseline(b,a,base,v)
    dates=SPEC['schedule'].get(b.d.name,[])
    if not dates:return dict(v67=z,**{k:z for k in NAMES})
    src=np.load(ROOT/'cache/X_train.npy',mmap_mode='r')
    day=np.load(ROOT/'cache/day_train.npy',mmap_mode='r')
    hist=np.isin(day,dates)
    items=keys('train')
    target=keys('test') if b.d.name=='test' else items
    delta=graph(items[hist],src[hist,4],target[b.d.rows],a[:,4])
    edit=.075*delta*(a[:,8]==0)
    write(OUT/f'coverage_{b.d.name}.json',dict(up=int((edit>0).sum()),down=int((edit<0).sum()),
             quantiles=np.quantile(edit[edit!=0],[.05,.25,.5,.75,.95]).tolist()))
    return dict(v67=z,related=z+edit,reach=z-edit,isolated=z+np.minimum(edit,0.))
if __name__=='__main__':
    experiment('v78/market.py',SPEC,variants,OUT)
    compare(OUT,NAMES)
