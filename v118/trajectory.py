"""Build three-display histories using only strictly earlier, within-date offer exposures."""
from v20.recent import ROOT,np,previous
from v9.history_shift import keys
OUT=ROOT/'results_v118/chain'
def links(b,a,prev,ok,dt):
    n=len(b.starts)
    row=np.repeat(np.arange(n),b.sizes)
    parent=np.full(n,-1,dtype=np.int32)
    delay=np.zeros(n)
    count=np.zeros(n,dtype=np.int32)
    # V20 checks day, item, increasing listing age and buyer-wide history size.
    stable=ok&(dt>=2)&(dt<=1800)&(a[:,4]==a[prev,4])&(a[:,9]==a[prev,9])&(a[:,8]==a[prev,8])
    i=np.flatnonzero(stable)
    if len(i):
        ix=i[np.lexsort((row[prev[i]],row[i]))]
        now,then=row[ix],row[prev[ix]]
        starts=np.r_[0,1+np.flatnonzero((np.diff(now)!=0)|(np.diff(then)!=0))]
        support=np.diff(np.r_[starts,len(ix)])
        now,then=now[starts],then[starts]
        low=np.minimum.reduceat(dt[ix],starts);high=np.maximum.reduceat(dt[ix],starts)
        good=np.flatnonzero((support>=2)&(high-low<=20))
        if len(good):
            order=good[np.lexsort((then[good],-support[good],high[good],now[good]))]
            take=order[np.r_[True,np.diff(now[order])!=0]]
            t=now[take]
            parent[t]=then[take];delay[t]=(low[take]+high[take])*.5;count[t]=support[take]
    return row,parent,delay,count

def history(b,a,prior=None):
    prev,ok,dt=previous(b,a) if prior is None else prior
    row,parent,delay,count=links(b,a,prev,ok,dt)
    grand=np.where(parent>=0,parent[parent],-1)
    assert not (grand==np.arange(len(grand))).any()
    c=row;mid=parent[c];old=grand[c]
    chain=old>=0
    current=ok&(row[prev]==mid)&(abs(dt-delay[c])<=20)
    skipped=ok&chain&(row[prev]==old)&(abs(dt-delay[c]-delay[mid])<=30)
    successive=current&chain&current[prev]
    # Verify intermittence by the complete display, not only by time-bucket pointers.
    part='test' if b.d.name=='test' else 'train'
    item=keys(part)[b.d.rows]
    ix=np.flatnonzero(skipped)
    if len(ix):
        for length in np.unique(b.sizes[mid[ix]]):
            rows=ix[b.sizes[mid[ix]]==length]
            mat=b.starts[mid[rows],None]+np.arange(length)
            skipped[rows]&=~np.any(item[rows,None]==item[mat],axis=1)
    phrases=np.load(ROOT/f'nn_cache/{part}_query.npy',mmap_mode='r')[b.d.rows[b.starts]]
    same=(phrases[mid]==phrases[c])&(mid>=0)
    back=(phrases[old]==phrases[c])&chain
    # 0 unrelated, 1/2 first shift, 3...7 second shift, 8/9 other repeat pointers.
    state=np.select([mid<0,~chain&~ok,~chain&current,~chain,~ok,successive,current&~ok[prev],current,skipped],
                    [0,1,2,8,3,6,4,7,5],9)
    state=np.where((mid<0)&ok,8,state)
    return dict(state=state,match=same,back=back,share=count[c]/b.sizes[c],
                source_share=count[mid]/b.sizes[mid]*chain,interval=delay[c],
                earlier_interval=delay[mid]*chain,repeated=ok)
