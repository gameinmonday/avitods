"""Agree with the development procedure on every test item; report only aggregates."""
from types import SimpleNamespace as NS
from v238.predict import test,load_model,MODEL,blocks
from v238.checks import score as research
from v238.material import ROOT,np,forecasts
from v233.base import write,digest
from v237.diagnose import graph
from evaluate import group_starts
import json,resource

def batches():
    def read(k):return np.load(ROOT/f'cache/{k}_test.npy',mmap_mode='r')
    g=read('g')
    starts=group_starts(g)
    sizes=np.diff(np.r_[starts,len(g)])
    b=NS(starts=starts,sizes=sizes,d=NS(group=g,item=read('item'),rows=np.arange(len(g)),name='test'))
    return b,read('X'),read('day')

def run():
    b,a,day=batches()
    path=ROOT/'results_v225/decision/memory'
    file=path/'scores.npy'
    assert digest(file)==json.loads((path/'export.json').read_text())['score_vector_sha256']
    s=np.load(file)
    for k,d in json.loads(MODEL.read_text())['source'].items():assert digest(ROOT/k)==d,k
    q=test(b,a,s)
    m=load_model()
    h=forecasts(b)
    for sub,rows in blocks(b,3071):
        wanted=research(sub,a[rows],s[rows],h[:,rows],m)
        np.testing.assert_array_equal(q[rows],wanted)
    old,r=graph(b,s);new,p=graph(b,q)
    np.testing.assert_array_equal(s[old],q[new])
    np.testing.assert_array_equal(r<10,p<10)
    np.testing.assert_array_equal(p[r>=10],r[r>=10])
    assert np.max(abs(p-r))<=1
    assert np.sum(p!=r)==np.sum(s!=q)
    change=np.logical_or.reduceat(r!=p,b.starts)
    changed=day[b.starts][change]
    movement={str(k):dict(queries=int((day[b.starts]==k).sum()),changed=int((changed==k).sum()),
              first=int(((p!=r)&(r==0)&(day==k)).sum())) for k in np.unique(day)}
    result=dict(model=digest(MODEL),source=digest(file),audit=digest(ROOT/'v238/audit.py'),
        independent_matching=True,rows=len(s),queries=len(b.starts),
        changed_top1=int(((p!=r)&(r==0)).sum()),changed_top10_order=int(change.sum()),
        changed_top10_set=0,exchanges=int(np.sum(r>p)),positions=np.bincount(r[r<p]+1,minlength=10)[1:].tolist(),
        by_day=movement,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
    write(MODEL.parent/'audit.json',result)
    print(result,flush=True)
if __name__=='__main__':run()
