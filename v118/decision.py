"""Apply the return-after-a-gap correction to a freshly reconstructed V109."""
import hashlib,io,json
from types import SimpleNamespace
from v109.decision import ROOT,score as v109,filehash,write,np,pd,KEYS,TYPES,PackingReference,diff
from v118.skip import adjustment
from evaluate import group_starts
OUT=ROOT/'results_v118/decision'
PREVIOUS='1bec70e5616af19c7183da9e43cdc359e28fc0c802cbe85d0aa151c8465941dd'
TXT='3ec285b6f690638140e033e0b7a428c2de962898a383c061176a0b29a0e847e2'
def choice():
    paths=['v118/skip.py','v118/trajectory.py','v109/decision.py','v20/recent.py','v9/history_shift.py']
    return dict(selected='intermittent',sha256=filehash(ROOT/'v118/decision.py'),source_sha256={x:filehash(ROOT/x) for x in paths},
          prior=PREVIOUS,rule='Apply V118 intermittent after V109 only on items that return from A to C and are absent in B. All clocks and predecessors are same-day and strictly earlier.')
def adjust(b,prior):
    buf=io.BytesIO();np.save(buf,prior,allow_pickle=False)
    assert hashlib.sha256(buf.getbuffer()).hexdigest()==PREVIOUS
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    g=np.load(ROOT/'cache/g_test.npy',mmap_mode='r')
    a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    np.testing.assert_array_equal(b.d.group,g)
    info={};delta=np.zeros(len(g),dtype=float)
    for d in np.unique(day):
        ix=np.flatnonzero(day==d)
        starts=group_starts(g[ix])
        mini=SimpleNamespace(d=SimpleNamespace(name='test',rows=ix,group=g[ix]),starts=starts,sizes=np.diff(np.r_[starts,len(ix)]))
        delta[ix]=adjustment(mini,a[ix])
        changed=np.count_nonzero(np.logical_or.reduceat(delta[ix]!=0,starts))
        info[str(d)]=dict(queries=int(changed),rows=int(np.count_nonzero(delta[ix])))
        ref=ROOT/f'v118/reference/chain/coverage_test{d}.json'
        if not ref.exists():ref=ROOT/f'results_v118/chain/coverage_test{d}.json'
        assert info[str(d)]==json.loads(ref.read_text())['intermittent']
    assert np.isfinite(delta).all() and np.all((delta>=-.32)&(delta<=0)) and np.all(a[delta<0,8]==0)
    pred=prior+delta
    ref=PackingReference(pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS])
    np.testing.assert_array_equal(ref.positions,b.d.item)
    np.testing.assert_array_equal(ref.groups,b.d.group)
    write(OUT/'vs_v109.json',dict(prior_packed_sha256=TXT,prior_scores_sha256=PREVIOUS,
        affected_searches=int(np.logical_or.reduceat(delta!=0,b.starts).sum()),changed_scores=int((delta!=0).sum()),
        by_day=info,**diff(ref,ref.indices(prior),ref.indices(pred))))
    return dict(intermittent=pred)
def score(b,base):
    return adjust(b,v109(b,base)['veto'])
if __name__=='__main__':write(OUT/'choice.json',choice())
