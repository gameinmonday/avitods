"""Reproduce the two fixed corrections from V171, V178 and V183. No use of test labels."""
from v183.decision import (ROOT,np,pd,KEYS,TYPES,write,filehash,PackingReference,diff,v161,retrieve,reference,meta,vector_sha,protect,json,
                           adjust as duplicate,ordered,shifts,WORDS)
from v201.sequence import signals,continuous,candidates,codes
OUT=ROOT/'results_v201/decision'
KEY='follow'
PRIOR=json.loads(reference(183,'decision/expensive/export.json').read_text())
V178=json.loads(reference(178,'decision/veto/export.json').read_text())
def choice():
    paths=['v183/decision.py','v187/units.py','v187/permuted.py','v194/interval.py','v197/cache.py','v198/slate.py','v201/sequence.py','v180/context.py']
    return dict(selected=KEY,sha256=filehash(ROOT/'v201/decision.py'),source_sha256={p:filehash(ROOT/p) for p in paths},
           prior=PRIOR['score_vector_sha256'],v178=V178['score_vector_sha256'],scale=meta(171)['score_vector_sha256'],
           rule='V183 in continuous V171 units. For a known view 1–600 seconds later than another visible item view add .18. Keep the resulting membership, then reorder the first ten by V187 reordered. Assign score magnitudes in sorted order before the internal permutation.')
def adjust(b,scale,vote,prior):
    assert vector_sha(prior)==PRIOR['score_vector_sha256']
    assert vector_sha(scale)==meta(171)['score_vector_sha256']
    assert vector_sha(vote)==V178['score_vector_sha256']
    a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    np.testing.assert_array_equal(b.d.group,np.load(ROOT/'cache/g_test.npy',mmap_mode='r'))
    np.testing.assert_array_equal(b.d.rows,np.arange(len(a)))
    x=np.load(WORDS/'signatures_test.npy',mmap_mode='r')[:,0]
    base=ordered(b,scale,vote)+shifts(b,a,x)['expensive']
    def order(s):return np.lexsort((b.d.item,-s,b.d.group))
    np.testing.assert_array_equal(order(base),order(prior))
    d=signals(b,a,codes('test'))
    pred=continuous(b,base,d)
    np.testing.assert_array_equal(order(pred),order(candidates(b,base,d)[KEY]))
    ref=PackingReference(pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS])
    np.testing.assert_array_equal(ref.groups,b.d.group)
    np.testing.assert_array_equal(ref.positions,b.d.item)
    first,mid,last=map(ref.indices,(prior,base+d[0],pred))
    stage2=diff(ref,mid,last)
    assert stage2['changed_top10_set']==0
    active=np.logical_or.reduceat(prior!=pred,b.starts)
    coverage={str(k):dict(queries=int((active&(day[b.starts]==k)).sum()),rows=int(np.count_nonzero((prior!=pred)&(day==k)))) for k in np.unique(day)}
    write(OUT/'vs_v183.json',dict(prior_packed_sha256=PRIOR['packed_sha256'],prior_scores_sha256=vector_sha(prior),
        affected_searches=int(active.sum()),changed_scores=int((prior!=pred).sum()),by_day=coverage,
        following_rows=int((d[0]!=0).sum()),reordered_rows=int((d[1]!=0).sum()),
        view_step=diff(ref,first,mid),title_step=stage2,**diff(ref,first,last)))
    return {KEY:pred}
def score(b,base):
    old=v161(b,base)['repeated']
    scale=retrieve(b,old)['specific']
    vote=protect(b,old,scale)['veto']
    prior=duplicate(b,scale,vote)['expensive']
    return adjust(b,scale,vote,prior)
def reuse(b,base):
    return adjust(b,np.load(ROOT/'results_v171/decision/specific/scores.npy'),np.load(ROOT/'results_v178/decision/veto/scores.npy'),np.load(ROOT/'results_v183/decision/expensive/scores.npy'))
if __name__=='__main__':write(OUT/'choice.json',choice())
