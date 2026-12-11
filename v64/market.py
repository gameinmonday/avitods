"""Compare price to typical quotes from multiple prior slates for the same query and category."""
import pandas as pd
from v61.age import experiment,ROOT,write,np,against59
from v59.rediscovery import signal,SPEC as archive
from v41.template import combine
OUT=ROOT/'results_v64/market'
SPEC={'primary':'market','schedule':archive['schedule'],'source':'All earlier training slates for the identical raw query and category. Each slate contributes one median log price among its top pCTR third. Center by median of medians. Shrink sparse and heterogeneous evidence. No targets in quote computation.',
      'rule':'Reward quotes modestly below the prior reference and suppress extremely cheap or expensive outliers. Controls isolate outlier penalty or a narrower focus on the market center. Retain V59 everywhere.',
      'gate':'Positive D1–2, D3 (3+ folds), D4, shifted/raw late and pooled vs V59.'}
def query_key(part,x):
    return combine(np.load(ROOT/f'nn_cache/{part}_query.npy',mmap_mode='r'),x[:,3])
def snapshot():
    x=np.load(ROOT/'cache/X_train.npy',mmap_mode='r')
    use=np.flatnonzero((x[:,16]>=.667)&(x[:,1]>0)&(x[:,15]>=8))
    group=np.load(ROOT/'cache/g_train.npy',mmap_mode='r')[use]
    day=np.load(ROOT/'cache/day_train.npy',mmap_mode='r')[use]
    df=pd.DataFrame(dict(query=query_key('train',x)[use],day=day,price=np.log1p(x[use,1].astype(float)),g=group))
    stats=df.groupby(['day','query','g'],sort=False).price.agg(['median','size']).reset_index()
    return stats.loc[stats['size']>=3,['day','query','median']]
def build(part):
    h=snapshot()
    x=np.load(ROOT/f'cache/X_{part}.npy',mmap_mode='r')
    q=query_key(part,x)
    day=np.load(ROOT/f'cache/day_{part}.npy',mmap_mode='r')
    out=np.zeros((len(x),3),np.float32);coverage={}
    for d in (range(1,5) if part=='train' else ['test']):
        data=h[h.day.isin(SPEC['schedule'][str(d)])]
        g=data.groupby('query')['median']
        stat=g.agg(['median','size'])
        mad=(data['median']-g.transform('median')).abs().groupby(data['query']).median()
        ix=np.flatnonzero(day==d) if part=='train' else np.arange(len(x))
        j=stat.index.get_indexer(q[ix])
        ix=ix[j>=0];j=j[j>=0]
        n=stat['size'].to_numpy()[j]
        trust=n/(n+2.5)*np.exp(-mad.to_numpy()[j]/.7)*np.where(x[ix,8]>0,.3,1.)
        distance=np.log1p(x[ix,1].astype(float))-stat['median'].to_numpy()[j]
        extreme=trust*np.interp(distance,[-3,-1.7,-1.,.85,1.7,3.],[-.19,-.11,0.,0.,-.045,-.09])
        bargain=.105*trust*np.exp(-((distance+.38)/.57)**2)
        center=.12*trust*np.exp(-(distance/.75)**2)
        out[ix]=np.column_stack((bargain+extreme,extreme,center))
        coverage[str(d)]={'any':len(j),'repeated':int((n>=2).sum())}
    OUT.mkdir(exist_ok=True,parents=True);write(OUT/f'coverage_{part}.json',coverage)
    np.save(OUT/f'{part}.npy',out)
def variants(b,a,base,v):
    part='test' if b.d.name=='test' else 'train'
    if not (OUT/f'{part}.npy').exists():build(part)
    z=v+signal(b,a)['affordable']
    return {k:z+u for k,u in zip(['market','extreme','center'],np.load(OUT/f'{part}.npy',mmap_mode='r')[b.d.rows].T)}
if __name__=='__main__':
    experiment('v64/market.py',SPEC,variants,OUT)
    against59(OUT,['market','extreme','center'])
    build('test')
