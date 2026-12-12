"""Reproduce the two fixed permutations, retaining the V201 score scale."""
from v206.decision import (ROOT,np,pd,KEYS,TYPES,write,filehash,PackingReference,diff,reference,vector_sha,json,
                           ordered,previous,correction,middle,PRIOR)
from v198.slate import rerank
from v204.rules import masks,plans
from v209.refit import infer
OUT=ROOT/'results_v209/decision'
KEY='joint'
WEIGHTS=reference(209,'learn/weights.json')
def choice():
    paths=['v201/decision.py','v201/sequence.py','v196/history.py','v180/context.py','v198/slate.py','v206/decision.py',
           'v204/rules.py','v204/fit.py','v204/pairs.cpp','v209/refit.py','v209/export.py']
    return dict(selected=KEY,sha256=filehash(ROOT/'v209/decision.py'),source_sha256={p:filehash(ROOT/p) for p in paths},
            prior=PRIOR['score_vector_sha256'],prior_packed=PRIOR['packed_sha256'],weights_sha256=filehash(WEIGHTS),
            rule='Within V201 top ten sort by V201 plus the V204 directed correction. Retain the prior score distribution, apply V206 price competition on places 4 to 10 and preserve the score distribution once more.')
def adjust(b,prior):
    assert vector_sha(prior)==PRIOR['score_vector_sha256']
    a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    np.testing.assert_array_equal(b.d.group,np.load(ROOT/'cache/g_test.npy',mmap_mode='r'))
    np.testing.assert_array_equal(b.d.rows,np.arange(len(a)))
    proxy=infer(WEIGHTS)
    discount=plans(masks(proxy),a[:,8]==0)['directed']
    assert np.isfinite(discount).all() and (discount<=0).all() and not np.any(discount[a[:,8]>0])
    interim=ordered(b,prior,rerank(b,prior,discount))
    delta=correction(b,a)
    pred=middle(b,interim,delta)
    ref=PackingReference(pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS])
    np.testing.assert_array_equal(ref.groups,b.d.group)
    np.testing.assert_array_equal(ref.positions,b.d.item)
    first,mid,last=map(ref.indices,(prior,interim,pred))
    change=diff(ref,first,last)
    assert change['changed_top10_set']==0
    assert diff(ref,mid,last)['changed_top1']==0
    active=np.logical_or.reduceat(prior!=pred,b.starts)
    coverage={str(k):dict(queries=int((active&(day[b.starts]==k)).sum()),rows=int(np.count_nonzero((prior!=pred)&(day==k)))) for k in np.unique(day)}
    write(OUT/'vs_v201.json',dict(prior_packed_sha256=PRIOR['packed_sha256'],prior_scores_sha256=vector_sha(prior),
        affected_searches=int(active.sum()),changed_scores=int((prior!=pred).sum()),by_day=coverage,
        proxy_nonzero=int((discount!=0).sum()),first=diff(ref,first,mid),second=diff(ref,mid,last),
        unchanged_after10=True,unchanged_score_scale=True,**change))
    return {KEY:pred}
def score(b,base):
    return adjust(b,previous(b,base)['follow'])
def reuse(b,base):
    path=ROOT/'results_v201/decision/follow/scores.npy'
    assert filehash(path)==PRIOR['score_vector_sha256']
    return adjust(b,np.load(path))
if __name__=='__main__':write(OUT/'choice.json',choice())
