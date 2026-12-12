"""Count test top-ten changes on calibrated V109 and V118 arrays. Aggregate output only."""
from types import SimpleNamespace
from v126.audit import ROOT,OUT,features,adjustment,keys,previous,group_starts,np,pd
from v19.bench import digest
import json

def read(v,recipe):
    folder=ROOT/f'results_v{v}/decision/{recipe}'
    path=folder/'scores.npy'
    assert digest(path)==json.loads((folder/'export.json').read_text())['score_vector_sha256']
    return np.load(path,mmap_mode='r')

def main():
    v109=read(109,'veto')
    v118=read(118,'intermittent')
    g=np.load(ROOT/'cache/g_test.npy',mmap_mode='r')
    tie=np.load(ROOT/'cache/item_test.npy',mmap_mode='r')
    a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    k=keys('test')
    rows=[]
    for d in np.unique(day):
        ix=np.flatnonzero(day==d)
        s=group_starts(g[ix])
        n=np.diff(np.r_[s,len(ix)])
        b=SimpleNamespace(d=SimpleNamespace(name='test',group=g[ix],rows=ix),starts=s,sizes=n)
        prior=previous(b,a[ix])
        ref=adjustment(b,a[ix],prior=prior,item=k[ix])
        np.testing.assert_array_equal(v109[ix]+ref,v118[ix])
        delta=features(b,a[ix],prior=prior,item=k[ix])['triad']
        np.testing.assert_array_equal(delta[delta!=0],ref[delta!=0])
        target=v109[ix]+delta
        width=np.minimum(n,10)
        start=np.cumsum(width)-width
        pick=np.repeat(s-start,width)+np.arange(width.sum())
        def rank(score):return np.lexsort((tie[ix],-score,g[ix]))[pick]
        new=rank(target)
        def membership(order):
            return order[np.lexsort((order,np.repeat(np.arange(len(s)),width)))]
        for other,old in [('v109',v109[ix]),('v118',v118[ix])]:
            bef=rank(old)
            rows.append(dict(day=int(d),reference=other,searches=len(s),slots=len(new),changed_rows=int((old!=target).sum()),
                  changed_scores=int(np.logical_or.reduceat(old!=target,s).sum()),
                  top1=int((bef[start]!=new[start]).sum()),positions=int((bef!=new).sum()),
                  top10_order=int(np.logical_or.reduceat(bef!=new,start).sum()),
                  top10_set=int(np.logical_or.reduceat(membership(bef)!=membership(new),start).sum())))
    frame=pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True,parents=True)
    frame.to_csv(OUT/'test_orders.csv',index=False)
    print(frame.to_string(index=False))
    print(frame.drop(columns='day').groupby('reference').sum().to_string())
if __name__=='__main__':main()
