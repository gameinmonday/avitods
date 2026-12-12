"""Independent, chronological definition of the V194 edit, including threshold and tie fixtures."""
from types import SimpleNamespace as NS
from v194.common import np,pd,ROOT,write,digest
from v194.compare_views import changes,OUT
from v183.decision import ordered,WORDS,shifts
from evaluate import group_starts
import json

def boundary():
    # Earlier lags 601 and 602 compared to 1s give differences of 600 and 601.
    a=np.zeros((9,13))
    a[:,8]=1
    a[:,9]=20
    a[:,10]=np.array([610,10,10,621,20,20,622,50,10])/3600.
    a[6,8]=0
    b=NS(starts=np.array([0,3,6,8]),sizes=np.array([3,3,2,1]))
    np.testing.assert_array_equal(changes(b,a)['following'],[0,.18,.18,0,0,0,0,0,0])
    # Permuting the rows inside a slate and changing category timestamps has no effect.
    target=changes(b,a)['following']
    perm=np.array([1,0,2,5,4,3,7,6,8])
    a[:,12]=np.arange(len(a))
    np.testing.assert_array_equal(changes(b,a[perm])['following'],target[perm])

def chronological(g,seen,hours):
    out=np.zeros(len(g))
    frame=pd.DataFrame(dict(g=g,h=hours))
    frame=frame.loc[seen&np.isfinite(hours)&(hours>=0)].copy()
    frame['t']=np.rint(frame.h.to_numpy(dtype=float)*3600.).astype(int)
    # Strictly older observations form a distinct group. Tied timestamps are interchangeable.
    samples=frame[['g','t']].drop_duplicates().sort_values(['g','t'])
    samples['following']=samples.groupby('g').t.diff(-1).between(-600,-1)
    use=frame.join(samples.set_index(['g','t'])[['following']],on=['g','t']).following
    out[use.index[use]]=.18
    return out

def test():
    arr=lambda k:np.load(ROOT/f'cache/{k}_test.npy',mmap_mode='r')
    a=arr('X');g=arr('g');day=arr('day')
    starts=group_starts(g)
    b=NS(starts=starts,sizes=np.diff(np.r_[starts,len(a)]),d=NS(group=g,item=arr('item'),name='test'))
    delta=changes(b,a)['following']
    raw=pd.read_csv(ROOT/'data/test.csv.gz',usecols=['search_id','user_item_views_7d','user_item_hours_since_view'])
    np.testing.assert_array_equal(pd.factorize(raw.search_id)[0],g)
    np.testing.assert_array_equal(chronological(g,raw.user_item_views_7d>0,raw.user_item_hours_since_view),delta)
    def previous(n,k):
        folder=ROOT/f'results_v{n}/decision'/k
        assert digest(folder/'scores.npy')==json.loads((folder/'export.json').read_text())['score_vector_sha256']
        return np.load(folder/'scores.npy')
    s=ordered(b,previous(171,'specific'),previous(178,'veto'))
    prior=s+shifts(b,a,np.load(WORDS/'signatures_test.npy',mmap_mode='r')[:,0])['expensive']
    def order(v):return np.lexsort((b.d.item,-v,g))
    left=order(prior)
    np.testing.assert_array_equal(left,order(previous(183,'expensive')))
    right=order(prior+delta)
    rank=np.arange(len(a))-np.repeat(b.starts,b.sizes)
    before=np.empty_like(left);after=np.empty_like(right)
    before[left]=rank;after[right]=rank
    assert np.all(after[delta!=0]<=before[delta!=0])
    changed=np.logical_or.reduceat((rank<10)&(left!=right),starts)
    top1=left[starts]!=right[starts]
    membership=np.logical_or.reduceat((before<10)!=(after<10),starts)
    active=np.logical_or.reduceat(delta!=0,starts)
    assert not np.any(changed&~active)
    def counts(take):
        rows=np.repeat(take,b.sizes)
        return dict(total=int(take.sum()),affected=int((active&take).sum()),rows=int(((delta!=0)&rows).sum()),
                    order=int((changed&take).sum()),members=int((membership&take).sum()),winner=int((top1&take).sum()))
    result={str(d):counts(day[starts]==d) for d in np.unique(day)}
    result['all']=counts(np.ones(len(starts),bool))
    write(OUT/'test_coverage.json',result)
    print(result,flush=True)

if __name__=='__main__':boundary();test()
