"""Label-free pCTR transport. Separate days and the two D0 query folds."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import json
from scipy.special import ndtr,ndtri,expit,logit
from v216.seed import Blocks, split, ROOT, digest, write

CACHE=Path(os.environ.get('AVITO_252','/dev/shm/avito252'))
OUT=ROOT/'results_v252/transport'
COLS=[0,18,19,20,21,22,23,36,45]


def cdf(x, c):
    order = np.lexsort((x,c))
    rev = np.empty_like(order)
    rev[order] = np.arange(len(order))
    codes, values = c[order], x[order]
    groups = np.r_[True, codes[1:]!=codes[:-1]]
    starts = np.flatnonzero(groups)
    count = np.diff(np.r_[starts,len(order)])
    borders = np.flatnonzero(groups | np.r_[True, values[1:]!=values[:-1]])
    length = np.diff(np.r_[borders,len(order)])
    ranks = np.repeat(borders+.5*length,length)-np.repeat(starts,count)
    n = np.repeat(count,count)[rev]
    return np.divide(ranks[rev],n),n


def warp(p, cat, day):
    # Map each pCTR mode to a fixed truncated logistic-normal template.
    # A 4000-impression prior keeps rare categories close to the global CDF.
    out=np.zeros(len(p),dtype=float)
    for high,mu,sigma in [(False,.064,.47),(True,.255,.29)]:
        use = (p>0) & ((p>=.16) == high)
        x=p[use]
        glob,_=cdf(x,day[use])
        local,n=cdf(x,day[use]*256+cat[use])
        q=(n*local+4000.*glob)/(n+4000.)
        cut=ndtr((logit(.16)-logit(mu))/sigma)
        q=(cut + (1.-cut)*q) if high else cut*q
        out[use]=expit(logit(mu)+sigma*ndtri(q))
    assert np.array_equal(p==0,out==0)
    assert np.array_equal(p>=.16,out>=.16)
    return out.astype(np.float32)


def features(p,g,loc):
    s = pd.Series(p)
    grouped=s.groupby(g,sort=False)
    m=grouped.median().to_numpy()[g]
    std=grouped.std(ddof=0).to_numpy()[g]
    z=(p-grouped.mean().to_numpy()[g])/(std+1.e-7)
    high=grouped.max().to_numpy()[g]
    local=s.groupby([g,loc],sort=False).transform('max').to_numpy()
    a=p.clip(.0001,.99)
    data=np.stack([np.log(a/(1-a))+2.25,z,(p-m)*10,m*6-1.,std*15.,(high-p)*8.,
                  p/(high+1.e-7),p/(local+1.e-7),np.log(a/(.001+m))],axis=1)
    assert np.isfinite(data).all()
    return np.rint(data.clip(-3.9,3.9)*32.).astype('int8')


def build(part):
    CACHE.mkdir(exist_ok=True,mode=0o700,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    data=Blocks(part)
    columns=np.load(ROOT/f'cache/X_{part}.npy',mmap_mode='r')
    cat=data.cat[data.group]
    day=data.day[data.group].astype('int32')
    assert np.array_equal(cat,columns[:,3])
    p=columns[:,0].copy()
    assert np.isfinite(p).all()
    batch=day.copy()
    if part=='train':
        batch[split(data)[data.group]==0]=-1
    ref=features(p,data.group,data.loc)
    cmp=(ref!=data.x[:,COLS]).mean(axis=0)
    print('raw verification',part,cmp,flush=True)
    assert cmp.max() < .0001
    new=warp(p,cat,batch)
    same=np.r_[False,data.group[1:]==data.group[:-1]]
    sort=np.lexsort((p,data.group))
    assert not (same[1:] & (new[sort][1:] < new[sort][:-1])).any()
    f=features(new,data.group,data.loc)
    fn=CACHE/f'{part}.npy'
    np.save(fn,f)
    np.save(CACHE/f'{part}_p.npy',new)
    rows=[]
    for d in np.unique(day):
        k=day==d
        for key,z in [('pctr',p[k]),('warped',new[k])]:
            u=np.quantile(z,[.01,.05,.25,.5,.75,.95,.99])
            rows.append(dict(day=d,feature=key,n=len(z),zero=int((z==0).sum()),
                             **dict(zip(['q01','q05','q25','q50','q75','q95','q99'],u))))
    pd.DataFrame(rows).to_csv(OUT/f'{part}.csv',index=False)
    write(OUT/f'{part}.json',dict(code=digest(Path(__file__)),cols=COLS,sha=digest(fn),
                p=digest(CACHE/f'{part}_p.npy'),n=len(p),raw_mismatches=cmp.tolist()))


def read(part,probability=False):
    rec=json.loads((OUT/f'{part}.json').read_text())
    fn=CACHE/(part+('_p' if probability else '')+'.npy')
    assert digest(fn)==rec['p' if probability else 'sha'] and digest(Path(__file__))==rec['code']
    return np.load(fn,mmap_mode='r')


if __name__=='__main__':
    build('train')
    build('test')
