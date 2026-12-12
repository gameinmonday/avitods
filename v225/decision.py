"""Add the V223 storage bonus to the independently verified V222 vector."""
from v222.decision import (ROOT,np,pd,KEYS,TYPES,write,filehash,PackingReference,diff,reference,vector_sha,json,
                           score as previous)
from v223.predict import test
OUT=ROOT/'results_v225/decision'
KEY='memory'
PRIOR_PATH=reference(222,'decision/six/export.json')
def prior():
    return json.loads(PRIOR_PATH.read_text())
def choice():
    paths=['v222/decision.py','v222/export.py','v223/measures.py','v223/predict.py','v225/export.py']
    return dict(selected=KEY,sha256=filehash(ROOT/'v225/decision.py'),source_sha256={p:filehash(ROOT/p) for p in paths},
            prior=prior()['score_vector_sha256'],prior_packed=prior()['packed_sha256'],
            rule='Start with V222. With no parsed quantity in the query, at least three offers with one unambiguous positive storage capacity and positive prices, and two sizes, add 0.15 if total price is at or below the median and cost per GB strictly below 90% of its median. Re-sort all candidates.')
def adjust(b,s):
    assert vector_sha(s)==prior()['score_vector_sha256']
    a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    delta=test(b,a)['memory']
    assert np.isin(delta,[0.,.15]).all()
    result=s+delta
    ref=PackingReference(pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS])
    np.testing.assert_array_equal(ref.groups,b.d.group)
    np.testing.assert_array_equal(ref.positions,b.d.item)
    first,last=map(ref.indices,(s,result))
    change=diff(ref,first,last)
    active=np.logical_or.reduceat(delta!=0,b.starts)
    coverage={str(k):dict(queries=int((active&(day[b.starts]==k)).sum()),rows=int(np.count_nonzero((delta!=0)&(day==k)))) for k in np.unique(day)}
    write(OUT/'vs_v222.json',dict(prior_packed_sha256=prior()['packed_sha256'],prior_scores_sha256=vector_sha(s),
        affected_searches=int(active.sum()),changed_scores=int((s!=result).sum()),by_day=coverage,**change))
    return {KEY:result}
def score(b,base):return adjust(b,previous(b,base)['six'])
def reuse(b,base):
    path=ROOT/'results_v222/decision/six/scores.npy'
    assert filehash(path)==prior()['score_vector_sha256']
    return adjust(b,np.load(path))
if __name__=='__main__':write(OUT/'choice.json',choice())
