"""Price granularity and temporal spacing of candidates within each search."""
import argparse
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
NAMES=[
    "posting_nearest_minutes","posting_nearest_relative_age","posting_within_hour_log_count",
    "posting_minutes_from_newest","price_round_digits","price_round_fraction",
    "price_ends_nine","price_ends_ninety_nine","price_ends_ninety_five",
    "price_distance_to_round_mantissa","price_nearest_other_log_gap","price_nearby_fraction",
    "price_smaller_match_fraction","posting_equal_age_price",
]
def features(x,g,cols):
    n=len(x); starts=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
    sizes=np.diff(np.r_[starts,n])
    age=x[:,cols.index('item_age_days')].astype('float64')
    price=x[:,cols.index('price')].astype('float64')
    assert np.isfinite(age).all() and np.isfinite(price).all()
    result=np.empty((n,len(NAMES)),dtype='float32')
    ix=np.lexsort((age,g))
    s=age[ix];sg=g[ix]
    gap=np.diff(s)*1440
    gap=np.where(np.diff(sg)==0,gap,np.inf)
    nearest=np.minimum(np.r_[np.inf,gap],np.r_[gap,np.inf])
    result[ix,0]=np.log1p(nearest)
    result[ix,1]=np.log1p(nearest/(np.maximum(1,s)))
    # searchsorted is global, so add a distinct monotone offset per query.
    off=g.astype('float64')*(max(1.,age.max()-age.min())+5.)
    order=np.argsort(age+off,kind='stable')
    t=(age+off)[order]
    count=np.searchsorted(t,t+1/24,side='right')-np.searchsorted(t,t-1/24,side='left')-1
    result[order,2]=np.log1p(count)
    age_min=np.minimum.reduceat(age,starts)
    result[:,3]=np.log1p(np.maximum(0,(age-np.repeat(age_min,sizes))*1440))
    p=np.rint(price).astype('int64').clip(min=1)
    roundness=np.zeros(n,dtype='int32')
    for digits in range(1,8):
        roundness+=p%10**digits==0
    result[:,4]=roundness
    result[:,5]=roundness/np.maximum(np.floor(np.log10(p)),1.)
    result[:,6]=p%10==9; result[:,7]=p%100==99; result[:,8]=p%100==95
    mantissa=p/10**np.floor(np.log10(p));result[:,9]=abs(mantissa-np.round(mantissa,1))
    logp=np.log1p(p); pp=logp+g.astype('float64')*(logp.max()-logp.min()+3.)
    order=np.argsort(pp,kind='stable')
    t=pp[order]; gs=g[order]
    gap=np.where(gs[1:]==gs[:-1],t[1:]-t[:-1],np.inf)
    result[order,10]=np.minimum(np.r_[np.inf,gap],np.r_[gap,np.inf])
    cheap=np.searchsorted(t,t-.05,side='left')
    hi=np.searchsorted(t,t+.05,side='right')
    med=np.searchsorted(t,t,side='left')
    result[order,11]=(hi-cheap-1)/np.repeat(np.maximum(sizes-1,1),sizes)
    result[order,12]=(med-cheap)/np.maximum(hi-cheap-1,1)
    # A same-price candidate posted within a minute often belongs to a batch.
    order=np.lexsort((age,price,g));a=age[order];p=price[order];gs=g[order]
    duplicate=(gs[1:]==gs[:-1])&(p[1:]==p[:-1])&(a[1:]-a[:-1]<=1/1440)
    result[order,13]=np.r_[False,duplicate]|np.r_[duplicate,False]
    result[~np.isfinite(result)]=np.nan
    return result
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HERE.parent)
    args=parser.parse_args()
    base=args.root/"cache";dst=args.root/"v2"/"cache";dst.mkdir(parents=True,exist_ok=True)
    names=json.loads((base/"names.json").read_text())
    for split in ("train","test"):
        x=np.load(base/f'X_{split}.npy',mmap_mode='r')
        g=np.load(base/f'g_{split}.npy',mmap_mode='r')
        arr=features(x,g,names)
        q=dst/f'offer_shape_{split}.npy';tmp=dst/f'offer_shape_{split}.part.npy'
        np.save(tmp,arr);tmp.replace(q)
    (dst/'offer_shape_names.json').write_text(json.dumps(NAMES))
if __name__=="__main__":
    main()
