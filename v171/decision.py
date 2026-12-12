"""Apply the learned similarity function to unseen items in each test display."""
import io,hashlib,json
from v161.decision import ROOT,np,pd,KEYS,TYPES,write,filehash,PackingReference,diff,score as v161,reference
from v171.contrast import contrast
from v168.train import from_dict
from v168.recover import pairs,torch,WORDS
OUT=ROOT/'results_v171/decision'
PRIOR=json.loads(reference(161,'decision/repeated/export.json').read_text())
WEIGHTS=reference(168,'learn/weights.json')
KEY='specific'
def choice():
    paths=['v171/contrast.py','v168/recover.py','v168/train.py','v161/decision.py','v31/intent.py']
    return dict(selected=KEY,sha256=filehash(ROOT/'v171/decision.py'),source_sha256={p:filehash(ROOT/p) for p in paths},
           prior=PRIOR['score_vector_sha256'],weights=filehash(WEIGHTS),
           rule='Apply the learned pair similarity logit to unviewed listings, centering within anchor and subtracting the mean response to up to eight control anchors. Frozen V168 coefficients and V161 base.')
def adjust(b,prior):
    torch.set_num_threads(1)
    buf=io.BytesIO();np.save(buf,prior,allow_pickle=False)
    assert hashlib.sha256(buf.getbuffer()).hexdigest()==PRIOR['score_vector_sha256']
    net=from_dict(json.loads(WEIGHTS.read_text()))
    a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    np.testing.assert_array_equal(b.d.group,np.load(ROOT/'cache/g_test.npy',mmap_mode='r'))
    np.testing.assert_array_equal(b.d.rows,np.arange(len(a)))
    link=pairs(b,a)
    deltas=contrast(b,a,net,link)
    delta=deltas[KEY]
    short=deltas['recent']
    assert np.isfinite(delta).all() and np.max(abs(delta))<=.1125+1e-12
    assert not np.any(delta[a[:,8]>0])
    assert not np.any(short[day>=10])
    pred=prior+delta
    active=np.logical_or.reduceat(delta!=0,b.starts)
    ref=PackingReference(pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS])
    np.testing.assert_array_equal(ref.groups,b.d.group)
    np.testing.assert_array_equal(ref.positions,b.d.item)
    coverage={str(d):dict(queries=int((active&(day[b.starts]==d)).sum()),rows=int(np.count_nonzero(delta[day==d])),
        anchors=int((day[link.source[link.length.cumsum()-link.length]]==d).sum())) for d in np.unique(day)}
    write(OUT/'vs_v161.json',dict(prior_packed_sha256=PRIOR['packed_sha256'],prior_scores_sha256=PRIOR['score_vector_sha256'],
        affected_searches=int(active.sum()),changed_scores=int(np.count_nonzero(delta)),by_day=coverage,
        weights=filehash(WEIGHTS),modifiers=filehash(WORDS/'test_modifiers.npy'),**diff(ref,ref.indices(prior),ref.indices(pred))))
    return {KEY:pred}
def score(b,base):return adjust(b,v161(b,base)['repeated'])
def reuse(b,base):return adjust(b,np.load(ROOT/'results_v161/decision/repeated/scores.npy'))
if __name__=='__main__':write(OUT/'choice.json',choice())
