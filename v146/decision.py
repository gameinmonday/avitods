"""Apply the two fitted, bounded shifts on top of a hash-verified V142 release."""
import io,hashlib,json
from v142.decision import ROOT,np,pd,KEYS,TYPES,write,filehash,PackingReference,diff,grammar,preposition,score as v142
OUT=ROOT/'results_v146/decision'
def reference(version,path):
    saved=ROOT/f'v{version}/reference'/path
    return saved if saved.is_file() else ROOT/f'results_v{version}'/path
PRIOR=json.loads(reference(142,'decision/purpose/export.json').read_text())
FIT=reference(146,'calibration/fit_test.json')
def choice():
    paths=['v146/fit.py','v146/baseline.py','v142/decision.py','v142/add.py','v134/grammar.py','v140/preposition.py']
    return dict(selected='separate',sha256=filehash(ROOT/'v146/decision.py'),source_sha256={p:filehash(ROOT/p) for p in paths},
             prior=PRIOR['score_vector_sha256'],coefficients=filehash(FIT),
             rule='Apply V146 two bounded softmax shifts for purpose and other licensed prepositions from the five historical days. Start with V142 and keep the same view and competitor restrictions.')
def adjust(b,prior):
    buf=io.BytesIO();np.save(buf,prior,allow_pickle=False)
    assert hashlib.sha256(buf.getbuffer()).hexdigest()==PRIOR['score_vector_sha256']
    info=json.loads(FIT.read_text())['separate']
    coef=info['coefficient']
    assert info['dates']==list(range(5)) and coef==[-.30,-.14]
    a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    np.testing.assert_array_equal(b.d.group,np.load(ROOT/'cache/g_test.npy',mmap_mode='r'))
    np.testing.assert_array_equal(b.d.rows,np.arange(len(a)))
    meta=json.loads(reference(142,'decision/vs_v118.json').read_text())
    paths=[m.OUT/'test.npy' for m in [grammar,preposition]]
    assert list(map(filehash,paths))==[meta['roles'],meta['prepositions']]
    role,code=[np.load(p,mmap_mode='r') for p in paths]
    possible=np.repeat(np.logical_or.reduceat(role==1,b.starts),b.sizes)&(role==2)&(a[:,8]==0)
    mask=np.column_stack([possible&(code>=2),possible&(code==1)])
    assert int(mask[:,0].sum())==meta['changed_scores']
    delta=mask@coef
    edits=preposition.changes(b,a,'test')
    np.testing.assert_array_equal(delta,np.where(edits['purpose']<0,coef[0],edits['licensed']))
    pred=prior+delta
    active=np.logical_or.reduceat(delta!=0,b.starts)
    ref=PackingReference(pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS])
    np.testing.assert_array_equal(ref.groups,b.d.group)
    np.testing.assert_array_equal(ref.positions,b.d.item)
    coverage={str(d):dict(queries=int((active&(day[b.starts]==d)).sum()),rows=int(np.count_nonzero(delta[day==d]))) for d in np.unique(day)}
    rows=json.loads(reference(140,'preposition/coverage_test.json').read_text())
    assert coverage=={d:x['licensed'] for d,x in rows.items()}
    write(OUT/'vs_v142.json',dict(prior_packed_sha256=PRIOR['packed_sha256'],prior_scores_sha256=PRIOR['score_vector_sha256'],
         affected_searches=int(active.sum()),changed_scores=int(np.count_nonzero(delta)),by_day=coverage,
         feature_counts=mask.sum(0).tolist(),coefficients=coef,**diff(ref,ref.indices(prior),ref.indices(pred))))
    return dict(separate=pred)
def score(b,base):return adjust(b,v142(b,base)['purpose'])
def reuse(b,base):return adjust(b,np.load(ROOT/'results_v142/decision/purpose/scores.npy'))
if __name__=='__main__':write(OUT/'choice.json',choice())
