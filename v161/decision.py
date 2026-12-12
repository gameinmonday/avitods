"""Apply a single pre-specified repeat threshold to verified V150 test scores."""
import io,hashlib,json
from v150.decision import ROOT,np,pd,KEYS,TYPES,write,filehash,PackingReference,diff,score as v150,reference
from v161.vintage import changes,check
OUT=ROOT/'results_v161/decision'
PRIOR=json.loads(reference(150,'decision/both/export.json').read_text())
def choice():
    paths=['v161/vintage.py','v150/decision.py']
    return dict(selected='repeated',sha256=filehash(ROOT/'v161/decision.py'),source_sha256={p:filehash(ROOT/p) for p in paths},
           prior=PRIOR['score_vector_sha256'],rule='Add .14 for at least two views of an item whose adjusted age was greater than 90 days at the most recent view.')
def adjust(b,prior):
    buf=io.BytesIO();np.save(buf,prior,allow_pickle=False)
    assert hashlib.sha256(buf.getbuffer()).hexdigest()==PRIOR['score_vector_sha256']
    a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    np.testing.assert_array_equal(b.d.group,np.load(ROOT/'cache/g_test.npy',mmap_mode='r'))
    np.testing.assert_array_equal(b.d.rows,np.arange(len(a)))
    check()
    delta=changes(a)['repeated']
    fields=['item_age_days','user_item_views_7d','user_item_hours_since_view']
    src=pd.read_csv(ROOT/'data/test.csv.gz',usecols=[*KEYS,*fields],dtype=TYPES)
    for i,f in zip([2,8,10],fields):
        np.testing.assert_array_equal(a[:,i],src[f].to_numpy(dtype=a.dtype))
    hours=src.user_item_hours_since_view
    use=(src.user_item_views_7d>=2)&(hours>=0)&((src.item_age_days-.125-hours/24)>90)
    np.testing.assert_array_equal(delta,.14*use.to_numpy())
    pred=prior+delta
    active=np.logical_or.reduceat(delta!=0,b.starts)
    ref=PackingReference(src[KEYS])
    np.testing.assert_array_equal(ref.groups,b.d.group)
    np.testing.assert_array_equal(ref.positions,b.d.item)
    coverage={str(d):dict(queries=int((active&(day[b.starts]==d)).sum()),rows=int(np.count_nonzero(delta[day==d]))) for d in np.unique(day)}
    write(OUT/'vs_v150.json',dict(prior_packed_sha256=PRIOR['packed_sha256'],prior_scores_sha256=PRIOR['score_vector_sha256'],
        affected_searches=int(active.sum()),changed_scores=int(np.count_nonzero(delta)),by_day=coverage,
        **diff(ref,ref.indices(prior),ref.indices(pred))))
    return dict(repeated=pred)
def score(b,base):return adjust(b,v150(b,base)['both'])
def reuse(b,base):return adjust(b,np.load(ROOT/'results_v150/decision/both/scores.npy'))
if __name__=='__main__':write(OUT/'choice.json',choice())
