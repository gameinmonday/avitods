"""Standardize same-day recurrence to an equal number of peer searches in each log."""
from v218.panel import read,group_starts,pd,np
from v9.history_shift import keys
PEERS=5000

def visibility(n,k=PEERS):
    # For m other occurrences in the N=n−1 peer displays, return
    # 1−choose(N−m,k)/choose(N,k) recursively, avoiding large factorials.
    assert n>k>0
    N=n-1
    cnt=np.arange(N,0,-1.)
    return 1.-np.r_[1.,np.cumprod(np.maximum(cnt-k,0.)/cnt)]

def append(frame,part):
    g=read(part,'g');day=read(part,'day')
    starts=group_starts(g)
    item=keys(part)
    for d in np.unique(day):
        use=frame.day==d
        rows=np.flatnonzero(day==d)
        ids=item[rows]
        st=group_starts(g[rows])
        np.testing.assert_array_equal(np.diff(np.r_[st,len(rows)]),frame.loc[use,'size'])
        counts,unique=pd.factorize(ids)
        count=np.bincount(counts)
        m=count[counts]-1
        vis=visibility(len(st))
        old=np.add.reduceat(m>0,st)/frame.loc[use,'size'].to_numpy()
        np.testing.assert_array_equal(old,frame.loc[use,'return_rate'])
        match=pd.Index(unique).get_indexer(frame.loc[use,'anchor'])
        assert np.all(match>=0)
        np.testing.assert_array_equal(count[match]>1,frame.loc[use,'leader_repeat'])
        frame.loc[use,'visible_phrase']=vis[frame.loc[use,'phrase_count']-1]
        frame.loc[use,'visible_leader']=vis[count[match]-1]
        frame.loc[use,'visible_share']=np.add.reduceat(vis[m],st)/frame.loc[use,'size'].to_numpy()
    return frame
