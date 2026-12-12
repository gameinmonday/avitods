"""Rebuild V118 and lower titles where the query noun denotes the use of another product."""
import hashlib,io,json
from v118.decision import ROOT,score as v118,filehash,write,np,pd,KEYS,TYPES,PackingReference,diff
from v142.add import text_delta
from v134 import grammar
from v140 import preposition
OUT=ROOT/'results_v142/decision'
PREVIOUS=json.loads((ROOT/'v118/reference/decision/intermittent/export.json' if (ROOT/'v118/reference/decision/intermittent/export.json').exists() else ROOT/'results_v118/decision/intermittent/export.json').read_text())
def choice():
    sources=['v142/add.py','v118/decision.py','v134/grammar.py','v140/preposition.py']
    return dict(selected='purpose',sha256=filehash(ROOT/'v142/decision.py'),source_sha256={p:filehash(ROOT/p) for p in sources},
                prior=PREVIOUS['score_vector_sha256'],lexicon=grammar.SPEC['lexicon'],
                rule='Subtract 0.14 from the verified V118 score for a permitted preposition and case in a title, with a direct alternative and no earlier item views. Do not change any other score.')
def adjust(b,prior):
    buf=io.BytesIO();np.save(buf,prior,allow_pickle=False)
    assert hashlib.sha256(buf.getbuffer()).hexdigest()==PREVIOUS['score_vector_sha256']
    a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    np.testing.assert_array_equal(b.d.group,np.load(ROOT/'cache/g_test.npy',mmap_mode='r'))
    np.testing.assert_array_equal(b.d.rows,np.arange(len(a)))
    # Always regenerate both feature blocks from the organizer's file. If stored training arrays
    # exist, record their fingerprints before recomputation and verify the fresh result matches.
    paths=[m.OUT/'test.npy' for m in (grammar,preposition)]
    prev=[filehash(p) if p.is_file() else None for p in paths]
    grammar.traits('test')
    preposition.traits('test')
    for orig,p in zip(prev,paths):
        if orig is not None:assert orig==filehash(p)
    delta=text_delta(b,a,*[np.load(p,mmap_mode='r') for p in paths])['purpose']
    np.testing.assert_array_equal(delta,preposition.changes(b,a,'test')['purpose'])
    assert np.all(a[delta<0,8]==0) and np.all(np.isin(delta,[0.,-.14]))
    pred=prior+delta
    active=np.logical_or.reduceat(delta!=0,b.starts)
    ref=PackingReference(pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS])
    np.testing.assert_array_equal(ref.positions,b.d.item)
    np.testing.assert_array_equal(ref.groups,b.d.group)
    coverage={str(d):dict(queries=int((active&(day[b.starts]==d)).sum()),rows=int(np.count_nonzero(delta[day==d]))) for d in np.unique(day)}
    check=ROOT/'v140/reference/preposition/coverage_test.json'
    if not check.exists():check=preposition.OUT/'coverage_test.json'
    rows=json.loads(check.read_text())
    assert coverage=={d:x['purpose'] for d,x in rows.items()}
    write(OUT/'vs_v118.json',dict(prior_packed_sha256=PREVIOUS['packed_sha256'],prior_scores_sha256=PREVIOUS['score_vector_sha256'],
            affected_searches=int(active.sum()),changed_scores=int(np.count_nonzero(delta)),by_day=coverage,
            roles=filehash(paths[0]),prepositions=filehash(paths[1]),**diff(ref,ref.indices(prior),ref.indices(pred))))
    return dict(purpose=pred)
def score(b,base):
    return adjust(b,v118(b,base)['intermittent'])
def reuse(b,base):
    return adjust(b,np.load(ROOT/'results_v118/decision/intermittent/scores.npy'))
if __name__=='__main__':write(OUT/'choice.json',choice())
