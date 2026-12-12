"""Only D0–D2. V161 residuals conditional on the current list and prior 7-day counts."""
from scipy.optimize import brentq
from v138.cache import dataset
from v164.context import ROOT,np,pd,current,PreparedNDCG,write

OUT=ROOT/'results_v165/early'
CUTS={
    'size':[30,35,40], 'strength':[.1,.2,.3,.4], 'spread':[.2,.5,1,2], 'age':[6,24,48,96],
    'category':[0,5,20,100,300], 'share':[0,.2,.5,.8], 'lift':[-.6,-.25,0.,.25,.6],
    'portion':[0,.005,.025,.1,.25,.5], 'coverage':[0,.03,.1,.25,.5],
    'count':[0,1,2,4], 'proportion':[0,.25,.5,.75,.99], 'relative_age':[.01,6,24,72],
    'rank':[.2,.5,.8,.95],'mixed_lag':[-72,-24,-6,6,24,72],
    'other_activity':[-.51,-.01,.01,.51], 'cat_supply':[.05,.25,.5,.75,.99],
    'return':[0,1], 'pctr':[.05,.1,.2,.3,.4]
}

def features(b,a):
    """Counts from this list only. History signatures proxy latent categories."""
    q=np.repeat(np.arange(len(b.sizes)),b.sizes)
    n=b.sizes[q]
    own=np.nan_to_num(a[:,8],nan=0.).astype(float)
    seen=(own>0).astype(float)
    hours=a[:,10]
    cat=np.nan_to_num(a[:,9],nan=0.).astype(float)
    share=np.nan_to_num(a[:,11],nan=0.)
    lag=a[:,12]
    history=a[:,7]>0
    known=(cat>0)&np.isfinite(lag)
    group=pd.MultiIndex.from_arrays([q,cat,lag,a[:,13]])
    g=pd.factorize(group,sort=False)[0]
    def total(w):return np.bincount(g,weights=w)[g]
    offers=np.bincount(g)[g]
    distinct=total(seen)
    events=total(own)
    other=distinct-seen
    other_events=events-own
    remainder=cat-own
    valid=known&(cat>=events)
    recent=seen*(hours<=24.)
    old=seen*(hours>72.)
    recent_others=total(recent)-recent
    old_others=total(old)-old
    time_balance=(recent_others-old_others)/np.maximum(other,1)
    # Latest time of a different listing in this group. Tied latest timestamps count as a peer.
    viewed=np.where(seen,hours,np.inf)
    mind=np.full(len(np.bincount(g)),np.inf)
    np.minimum.at(mind,g,viewed)
    most_recent=(viewed==mind[g])&(seen>0)
    unique=most_recent&(total(most_recent)==1)
    second=np.full_like(mind,np.inf)
    np.minimum.at(second,g,np.where(unique,np.inf,viewed))
    other_min=np.where(unique,second[g],mind[g])
    category_supply=offers/n
    strength=np.maximum.reduceat(a[:,0],b.starts)[q]
    spread=a[:,20]/np.maximum(.001,a[:,19])
    return dict(own=own,seen=seen,hours=hours,cat=cat,share=share,lag=lag,n=n,known=known,history=history,
        cat_supply=category_supply,lift=share-category_supply,strong=strength,spread=spread,
        rank=a[:,16],pctr=a[:,0],other=other,other_events=other_events,valid=valid,offers=offers,
        recent=recent_others,old=old_others,time_balance=time_balance,relative_hours=hours-lag,
        peer_age=hours-other_min,independent=other/np.maximum(1,remainder),outside=(cat-events)/np.maximum(1,cat),
        unique_rate=other/np.maximum(1,other_events),coverage=other/np.maximum(1,offers-1),
        own_rate=own/np.maximum(1,cat),share_peer=np.maximum(remainder,0.)/np.maximum(1,np.nan_to_num(a[:,7],nan=0.)-own))

def diagnostics(x):
    c=lambda k,v:np.searchsorted(CUTS[k],v)
    seen=x['seen']>0
    valid=x['valid']
    peer=valid&(x['other']>0)
    cat=x['known']
    features={
      'size':c('size',x['n']), 'strength':c('strength',x['strong']), 'spread':c('spread',x['spread']),
      'category':c('category',x['cat']), 'share':c('share',x['share']), 'age':c('age',x['lag']),
      'cat_supply':c('cat_supply',x['cat_supply']),'lift':c('lift',x['lift']),
      'count':c('count',x['other']), 'portion':c('portion',x['independent']),
      'coverage':c('coverage',x['coverage']), 'other_activity':c('other_activity',x['time_balance']),
      'outside':c('proportion',x['outside']), 'unique':c('proportion',x['unique_rate']),
      'recent':c('count',x['recent']), 'old':c('count',x['old']),
      'share_peer':c('share',x['share_peer']), 'own_rate':c('portion',x['own_rate']),
      'relative_age':c('relative_age',x['relative_hours']),'mixed_lag':c('mixed_lag',x['peer_age']),
      'pctr':c('pctr',x['pctr']), 'rank':c('rank',x['rank']),'own_age':c('age',x['hours'])}
    for k,v in features.items():
        m=peer if k in ['unique','other_activity','mixed_lag'] else valid
        if k in ['size','strength','spread','pctr','rank','own_age']:m=x['history']
        yield 'seen_'+k,np.where(seen&m,v,-1)
        if k not in ['own_rate','relative_age','mixed_lag','own_age','pctr','rank','size','strength','spread']:
            yield 'new_'+k,np.where(~seen&m,v,-1)
        if k not in ['pctr','rank']:
            yield 'return_x_'+k,np.where(seen&m,c('return',x['own'])*10+v,-1)
    for f in ['age','category','share','lift','coverage','portion']:
        for more in ['size','strength','rank','spread']:
            yield f+'_x_'+more,np.where(valid,10*features[f]+features[more],-1)
    for f in ['share','category','lift','relative_age','other_activity','count']:
        mask=seen&valid
        if f=='other_activity':mask&=peer
        yield 'own_age_x_'+f,np.where(mask,10*features['own_age']+features[f],-1)
    yield 'category_x_age',np.where(cat,10*features['category']+features['age'],-1)
    yield 'share_x_age',np.where(cat,10*features['share']+features['age'],-1)
    yield 'seen_x_recent_older',np.where(peer,100*seen+10*features['recent']+features['old'],-1)

def one(day):
    assert day in range(3)
    b,a,z=dataset(day)
    score=current(b,a,z)[0]
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    mask=(m.ideal>0)&(b.sizes>=10)
    order=np.lexsort((b.d.item,-score,b.d.group))
    widths=np.minimum(b.sizes[mask],16)
    first=np.cumsum(widths)-widths
    ix=order[np.repeat(b.starts[mask]-first,widths)+np.arange(widths.sum())]
    target=b.d.y[ix]
    actual=target/np.repeat(m.ideal[mask],widths)
    contact=actual*(target==3)
    total=np.add.reduceat(actual,first)
    def expected(slope):
        val=np.exp(slope*score[ix])
        return val*np.repeat(total/np.add.reduceat(val,first),widths)
    slope=brentq(lambda t:score[ix]@(actual-expected(t)),.01,2.)
    pred=expected(slope)
    rows=[]
    x={k:v[ix] for k,v in features(b,a).items()}
    for name,values in diagnostics(x):
        for code in np.unique(values):
            if code<0:continue
            inside=values==code
            n=np.add.reduceat(inside,first)
            keep=(n>0)&(n<widths)&(total>0)
            def q(v):return np.add.reduceat(v*inside,first)[keep]
            y,e=q(actual),q(pred)
            delta=y-e
            rows.append(dict(day=day,feature=name,code=int(code),queries=keep.sum(),support=n[keep].sum(),
                observed=y.sum(),expected=e.sum(),contact=q(contact).sum(),delta=delta.sum(),ss=delta@delta))
    print(day,slope,len(rows),flush=True)
    return pd.DataFrame(rows),slope

def main():
    runs=[one(i) for i in range(3)]
    OUT.mkdir(exist_ok=True,parents=True)
    write(OUT/'definition.json',dict(cuts=CUTS,slopes=[float(s) for _,s in runs],top=16,min_size=10,
        clustered='sum per-query residual / sqrt(sum squared query residuals), descriptive statistic only'))
    table=pd.concat([d for d,_ in runs])
    table['z']=table.delta/np.sqrt(table.ss.where(table.ss>1e-12))
    table.to_csv(OUT/'diagnostics.csv',index=False)
    g=table.groupby(['feature','code'])
    stats=g[['queries','support','observed','expected','contact','delta','ss']].sum()
    stats['ratio']=stats.observed/stats.expected
    stats['z']=stats.delta/np.sqrt(stats.ss.where(stats.ss>1e-12))
    stats=stats.join(table.pivot(index=['feature','code'],columns='day',values='z').add_prefix('d'))
    stats['stable']=np.sign(stats[['d0','d1','d2']]).eq(np.sign(stats.z),axis=0).all(axis=1)
    stats=stats.sort_values('z',key=abs,ascending=False)
    stats.to_csv(OUT/'stability.csv')
    print(stats[stats.stable&(stats.expected>=40)].head(20).round(2).to_string())
if __name__=='__main__':main()
