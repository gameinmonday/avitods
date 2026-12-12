"""Rebuild V81 and downrank near-simultaneous postings with resolved, nonzero time gaps."""
import hashlib,io
from v81.export import load67,filehash,restore as restore81,changes,ROOT,np,pd,json,write
from v20.export import OPTIONS,export,verify_formula,KEYS,TYPES,PackingReference,diff
from v102.burst import OUT,effects,array
MODEL='different'
V81_SCORES='e6b0d4114a02b215cf3a29e8dff9a50aa4bf7ef439e58b78d7102839c4b9fb5f'
V81_PACKED='5c3c6cad4f7a47ed6f09bc8fc7c34ac6ce5b5a75a92c17e2169c116bf2f944f5'
def score(b,base):
    a=array(b)
    prior=load67(b,base)+changes(b.d.group,a)[0]['two_days']
    stream=io.BytesIO();np.save(stream,prior,allow_pickle=False)
    assert hashlib.sha256(stream.getbuffer()).hexdigest()==V81_SCORES
    shape=array(b,'offer_shape','v2/cache')
    delta=effects(a,shape)[MODEL]
    new=prior+delta
    assert np.isfinite(new).all() and np.all(delta<=0) and not np.any(delta[shape[:,0]==0])
    keys=pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS]
    ref=PackingReference(keys)
    date=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    before,after=ref.indices(prior),ref.indices(new)
    old=ROOT/'results_v81/window/two_days/submission-top10.txt'
    if old.is_file():
        assert filehash(old)==V81_PACKED
        np.testing.assert_array_equal(ref.verify(old,prior),before)
    changed=np.logical_or.reduceat(new!=prior,b.starts)
    write(OUT/'vs_v81.json',dict(prior_packed_sha256=V81_PACKED,prior_scores_sha256=V81_SCORES,
           changed_scores=int(np.sum(new!=prior)),affected_searches=int(changed.sum()),
           by_day={str(d):int((changed&(date[b.starts]==d)).sum()) for d in np.unique(date)},
           **diff(ref,before,after)))
    return {MODEL:new}
def restore():
    restore81()
    verify_formula('v102','burst')
    OPTIONS[MODEL]=(score,'v102','burst',MODEL)
def main():
    restore()
    export([MODEL])
    dest=OUT/MODEL
    path=dest/'export.json'
    report=json.loads(path.read_text())
    report.update(source='V81 with close publication pairs. Nonzero interval <90 s selected after comparing three variants.',
        score_vector_sha256=filehash(dest/'scores.npy'),vs_v81=json.loads((OUT/'vs_v81.json').read_text()))
    assert filehash(dest/'submission-top10.txt')==report['packed_sha256']
    write(path,report)
    print(report['packed_sha256'],report['vs_v81'])
if __name__=='__main__':main()
