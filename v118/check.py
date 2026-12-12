"""Test the causal history projection on three consecutive slates and a fourth future slate."""
from unittest.mock import patch
from types import SimpleNamespace as NS
import json
from v20 import recent
from v118 import trajectory
from v118.chain import corrections,np,OUT,write,NAMES

def make(age=(10,100,200),day=(8,8,8),seen=False,wrong_count=False):
    n=len(age);width=12
    items=[[0,1,2,*range(10,19)],[0,1,6,*range(20,29)],[0,6,2,*range(30,39)],[0,1,2,*range(40,49)]]
    item=np.array(items[:n]).ravel()
    arr=np.arange(n)
    a=np.zeros((len(item),17))
    a[:,2]=np.repeat(np.array(age)/86400.,width)
    a[:,16]=.9
    if seen:a[item==2,8]=1
    if wrong_count:a[width:2*width,7]=11
    g=np.repeat(arr,width)
    b=NS(d=NS(name='test',group=g,rows=np.arange(len(g))),starts=arr*width,sizes=np.full(n,width))
    def source(path,**options):
        if path.name=='day_test.npy':return np.repeat(day,width)
        if path.name=='test_query.npy':return g
        raise ValueError(path)
    with patch.object(recent,'keys',return_value=item),patch.object(trajectory,'keys',return_value=item),patch.object(np,'load',side_effect=source):
        h=trajectory.history(b,a)
    return h,corrections(a,h)

def main():
    x,d=make()
    np.testing.assert_array_equal(x['state'][24:28],[6,4,5,3])
    np.testing.assert_array_equal(d['chain'][24:28],[-.32,-.32,-.32,0])
    assert np.count_nonzero(d['chain'])==3
    assert np.count_nonzero(d['intermittent'])==1
    assert np.count_nonzero(d['consecutive'])==2
    np.testing.assert_array_equal(d['chain'],d['intermittent']+d['consecutive'])
    assert not make(seen=True)[1]['intermittent'].any()
    for args in [dict(wrong_count=True),dict(age=(100,100,200)),dict(day=(8,9,9)),dict(age=(10,100,2500))]:
        assert not make(**args)[1]['chain'].any()
    future=make(age=(10,100,200,400),day=(8,8,8,8))[1]
    for k in NAMES:np.testing.assert_array_equal(future[k][:36],d[k])
    report=[json.loads((OUT/f'coverage_test{i}.json').read_text()) for i in range(8,13)]
    r={k:{v:sum(o[k][v] for o in report) for v in ['queries','rows']} for k in NAMES}
    write(OUT/'checks.json',dict(chronology=True,disjoint=True,test=r))
    print(r)
if __name__=='__main__':main()
