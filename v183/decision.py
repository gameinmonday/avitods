"""Use only the test slate and the two verified previous score vectors."""
from v178.decision import ROOT,np,pd,KEYS,TYPES,write,filehash,PackingReference,diff,v161,retrieve,reference,meta,vector_sha,adjust as protect,json
from v180.context import ordered
from v183.duplicate import shifts,WORDS
OUT=ROOT/'results_v183/decision'
KEY='expensive'
PRIOR=json.loads(reference(178,'decision/veto/export.json').read_text())
def choice():
    paths=['v183/duplicate.py','v183/early.py','v180/context.py','v41/template.py','v178/decision.py']
    return dict(selected=KEY,sha256=filehash(ROOT/'v183/decision.py'),source_sha256={p:filehash(ROOT/p) for p in paths},
           prior=PRIOR['score_vector_sha256'],scale=meta(171)['score_vector_sha256'],
           rule='For three or more V41 exact long titles within a query, reduce the score of unseen items by .40 for a single common price or by .10 if above the minimum in a mixed-price group. Apply to the continuous V178 order using sorted V171 values.')
def adjust(b,scale,prior):
    assert vector_sha(prior)==PRIOR['score_vector_sha256']
    assert vector_sha(scale)==meta(171)['score_vector_sha256']
    a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    np.testing.assert_array_equal(b.d.group,np.load(ROOT/'cache/g_test.npy',mmap_mode='r'))
    np.testing.assert_array_equal(b.d.rows,np.arange(len(a)))
    x=np.load(WORDS/'signatures_test.npy',mmap_mode='r')[:,0]
    base=ordered(b,scale,prior)
    delta=shifts(b,a,x)[KEY]
    assert np.isin(delta,[0.,-.4,-.1]).all() and not delta[a[:,8]>0].any()
    active=np.logical_or.reduceat(delta!=0,b.starts)
    adjusted=base+delta
    pred=np.where(np.repeat(active,b.sizes),adjusted,prior)
    def order(s):return np.lexsort((b.d.item,-s,b.d.group))
    np.testing.assert_array_equal(order(pred),order(adjusted))
    ref=PackingReference(pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS])
    np.testing.assert_array_equal(ref.groups,b.d.group)
    np.testing.assert_array_equal(ref.positions,b.d.item)
    coverage={str(d):dict(queries=int((active&(day[b.starts]==d)).sum()),rows=int(np.count_nonzero((prior!=pred)&(day==d)))) for d in np.unique(day)}
    write(OUT/'vs_v178.json',dict(prior_packed_sha256=PRIOR['packed_sha256'],prior_scores_sha256=vector_sha(prior),
        affected_searches=int(active.sum()),changed_scores=int((prior!=pred).sum()),by_day=coverage,
        uniform_rows=int((delta==-.4).sum()),above_min_rows=int((delta==-.1).sum()),**diff(ref,ref.indices(prior),ref.indices(pred))))
    return {KEY:pred}
def score(b,base):
    old=v161(b,base)['repeated']
    scale=retrieve(b,old)['specific']
    return adjust(b,scale,protect(b,old,scale)['veto'])
def reuse(b,base):
    return adjust(b,np.load(ROOT/'results_v171/decision/specific/scores.npy'),np.load(ROOT/'results_v178/decision/veto/scores.npy'))
if __name__=='__main__':write(OUT/'choice.json',choice())
