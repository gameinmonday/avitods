"""Audit proposed changes in membership of the first ten by three probabilities of contact."""
from v171.decision import ROOT,np,pd,KEYS,TYPES,write,filehash,PackingReference,diff,v161,reference,adjust as retrieve
from v67.export import checkpoint,tiny,SEEDS,probabilities,torch
from v178.edge import edge
import io,json,hashlib
OUT=ROOT/'results_v178/decision'
KEY='veto'
def meta(version):
    return json.loads(reference(version,'decision/'+{161:'repeated',171:'specific'}[version]+'/export.json').read_text())
def choice():
    paths=['v178/edge.py','v171/decision.py','v67/export.py','v10/tiny_contacts.py']
    return dict(selected=KEY,sha256=filehash(ROOT/'v178/decision.py'),source_sha256={p:filehash(ROOT/p) for p in paths},
           priors={str(v):meta(v)['score_vector_sha256'] for v in (161,171)},
           heads={str(s):filehash(checkpoint(s)) for s in SEEDS},
           rule='Always protect the previously seen winner. For a change of top ten membership require at least one V6 seed predicting nonnegative net change in summed P(contact). Keep the proposed reordering among the incumbent ten otherwise.')
def vector_sha(x):
    buf=io.BytesIO()
    np.save(buf,x,allow_pickle=False)
    return hashlib.sha256(buf.getbuffer()).hexdigest()
def predict(b):
    torch.set_num_threads(1)
    data=tiny.csv_data(ROOT/'data/test.csv.gz',None)
    p=[probabilities(b.d)]
    for seed in SEEDS:
        model,spec=tiny.load_checkpoint(checkpoint(seed))
        assert spec['settings']['seed']==seed
        p.append(tiny.predict_proba(model,spec,data))
    proba=np.stack(p)
    assert proba.shape==(3,len(b.d.rows),3)
    np.testing.assert_allclose(proba.sum(2),1.,atol=2.e-6,rtol=0)
    return proba
def adjust(b,old,prior):
    assert vector_sha(old)==meta(161)['score_vector_sha256']
    assert vector_sha(prior)==meta(171)['score_vector_sha256']
    a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    np.testing.assert_array_equal(b.d.group,np.load(ROOT/'cache/g_test.npy',mmap_mode='r'))
    np.testing.assert_array_equal(b.d.rows,np.arange(len(a)))
    probs=predict(b)
    target=edge(b,a,old,prior,probs)[KEY]
    ref=PackingReference(pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS])
    np.testing.assert_array_equal(ref.groups,b.d.group)
    np.testing.assert_array_equal(ref.positions,b.d.item)
    # Preserve exact prior CSV scores in every group whose order is already correct.
    def order(v):return np.lexsort((b.d.item,-v,b.d.group))
    original,proposal,desired=map(order,(old,prior,target))
    active=np.logical_or.reduceat(proposal!=desired,b.starts)
    pred=np.where(np.repeat(active,b.sizes),target,prior)
    np.testing.assert_array_equal(order(pred),desired)
    seen=a[original[b.starts],8]>0
    np.testing.assert_array_equal(desired[b.starts[seen]],original[b.starts[seen]])
    final=ref.indices(pred)
    coverage={str(d):dict(queries=int((active&(day[b.starts]==d)).sum()),rows=int(np.count_nonzero((prior!=pred)&(day==d)))) for d in np.unique(day)}
    info=dict(affected_searches=int(active.sum()),changed_scores=int((prior!=pred).sum()),by_day=coverage,head_sha256=vector_sha(probs))
    for v,x in ((161,old),(171,prior)):
        write(OUT/f'vs_v{v}.json',dict(prior_packed_sha256=meta(v)['packed_sha256'],prior_scores_sha256=vector_sha(x),
            **(info if v==171 else {}),**diff(ref,ref.indices(x),final)))
    return {KEY:pred}
def score(b,base):
    old=v161(b,base)['repeated']
    prior=retrieve(b,old)['specific']
    return adjust(b,old,prior)
def reuse(b,base):
    return adjust(b,np.load(ROOT/'results_v161/decision/repeated/scores.npy'),np.load(ROOT/'results_v171/decision/specific/scores.npy'))
if __name__=='__main__':write(OUT/'choice.json',choice())
