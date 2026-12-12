"""Small tests of the local lookup key, missing markets and co-exposure graph."""
import numpy as np
from types import SimpleNamespace
import json
from v240.verify import make
from v240.build import ROOT,compile_engine,sha
from v255.market import estimate
from v255.cluster_index import links
from v255.features import center

def location_check(engine):
    words=(3,7,9)
    rows=[(i,0,i*10,i,1,11,0,words) for i in [1,2,3,4,5,6]]
    rows.extend([(2,0,200,7,5,11,1,words),(7,0,50,5,1,13,0,words),
                 (8,1,20,1,1,11,0,words)])
    train=make(rows)
    train['location'][6]=100
    target=make([(6,1,p,4.5,2,11,1,words) for p in (30,150,30)])
    target['location']=(17,100,99)
    x,stats=estimate(engine,train,target,'1')
    np.testing.assert_array_equal(x[:,0],[5,1,0])
    np.testing.assert_array_equal(x[:,7],[.5,0,0])
    np.testing.assert_array_equal(x[:,8],np.float16([.8,0,0]))
    assert stats['unseen_market']==1 and stats['reference']==[8]
    return len(target)

def graph_check():
    words=(3,7)
    entries=[(loc,i) for loc in [1,2] for i in range(1,7)]
    entries.extend((3,i) for i in range(11,21))
    # Duplicate exposure many times to ensure distinct item IDs drive overlap.
    entries.extend((loc,101) for loc in [1,3] for _ in range(20))
    history=make([(i,0,10,1,1,1,1,words) for loc,i in entries])
    history['location']=[loc for loc,i in entries]
    a,b,w,stats=links(history)
    assert list(a)==[1,2,3] and b[0]==b[1]!=b[2] and list(w)==[2,2,1]
    assert stats['edges']==1 and stats['shared_listings']==7
    again=links(history[::-1])
    for original,reversed_data in zip((a,b,w),again[:3]):np.testing.assert_array_equal(original,reversed_data)
    return len(history)

def index_check():
    b=SimpleNamespace(starts=np.array([0,5,9]),sizes=np.array([5,4,2]),
              d=SimpleNamespace(group=np.repeat([1,4,8],[5,4,2])))
    values=np.array([2.,0.,1.,100.,-1., 5.,4.,2.,3., 1.,5.])
    usable=np.ones(len(values),bool)
    usable[3]=False
    m,n=center(b,values,usable)
    np.testing.assert_array_equal(n,np.repeat([4,4,2],b.sizes))
    np.testing.assert_array_equal(m,np.repeat([.5,3.5,0.],b.sizes))
    return len(values)

if __name__=='__main__':
    counts=dict(markets=location_check(compile_engine()),graph=graph_check(),index=index_check())
    sources=['v255/market.py','v255/cluster_index.py','v255/features.py','v255/verify.py','v240/peers.cpp']
    data=dict(tests=counts,sources={k:sha(ROOT/k) for k in sources})
    (ROOT/'results_v255/verify.json').write_text(json.dumps(data,indent=2)+'\n')
    print(counts)
