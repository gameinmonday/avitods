"""Calculate both V150 text signals from the raw CSV and apply them only to verified V146 scores."""
import io,hashlib,json
from v146.decision import ROOT,np,pd,KEYS,TYPES,write,filehash,PackingReference,diff,score as v146,reference
from v150.intent import offsets
from v149.opaque import traits
from v148 import rental
OUT=ROOT/'results_v150/decision'
PRIOR=json.loads(reference(146,'decision/separate/export.json').read_text())
def choice():
    paths=['v150/intent.py','v149/opaque.py','v149/reference.py','v148/rental.py','v146/decision.py','v134/grammar.py']
    return dict(selected='both',sha256=filehash(ROOT/'v150/decision.py'),source_sha256={p:filehash(ROOT/p) for p in paths},
         prior=PRIOR['score_vector_sha256'],rule='Apply V149 strong and V148 intent to V146 separate. Use the original text and per-search prices. No user or target IDs as predictors.')
def signals(part):
    data=[[],[],[]]
    for frame in pd.read_csv(ROOT/f'data/{part}.csv.gz',usecols=['query','title'],chunksize=100000,keep_default_na=False):
        q=frame['query'].to_numpy();t=frame.title.to_numpy()
        idx,un=pd.factorize(q)
        data[0].append(np.fromiter(map(traits,q,t),np.uint8,len(q)))
        data[1].append(np.fromiter(map(rental.title,t),np.uint8,len(t)))
        data[2].append(np.fromiter(map(rental.request,un),bool,len(un))[idx])
    return [np.concatenate(p) for p in data]
def adjust(b,prior):
    buf=io.BytesIO();np.save(buf,prior,allow_pickle=False)
    assert hashlib.sha256(buf.getbuffer()).hexdigest()==PRIOR['score_vector_sha256']
    a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    np.testing.assert_array_equal(b.d.group,np.load(ROOT/'cache/g_test.npy',mmap_mode='r'))
    np.testing.assert_array_equal(b.d.rows,np.arange(len(a)))
    rental.check()
    x,offers,asks=signals('test')
    rules=offsets(b,a,x,offers,asks)
    extra=rules['both']-rules['rental']
    assert (a[rules['both']!=0,8]==0).all()
    head=np.repeat(np.logical_or.reduceat(x==1,b.starts),b.sizes)
    np.testing.assert_allclose(extra,-.30*(head&np.isin(x,[3,7])&(a[:,8]==0)),atol=1e-15,rtol=0)
    delta=rules['both']
    pred=prior+delta
    active=np.logical_or.reduceat(delta!=0,b.starts)
    ref=PackingReference(pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS])
    np.testing.assert_array_equal(ref.groups,b.d.group)
    np.testing.assert_array_equal(ref.positions,b.d.item)
    coverage={str(d):dict(queries=int((active&(day[b.starts]==d)).sum()),rows=int(np.count_nonzero(delta[day==d]))) for d in np.unique(day)}
    write(OUT/'vs_v146.json',dict(prior_packed_sha256=PRIOR['packed_sha256'],prior_scores_sha256=PRIOR['score_vector_sha256'],
        affected_searches=int(active.sum()),changed_scores=int(np.count_nonzero(delta)),by_day=coverage,
        features=[hashlib.sha256(t.tobytes()).hexdigest() for t in (x,offers,asks)],
        rental_up=int((rules['rental']>0).sum()),rental_down=int((rules['rental']<0).sum()),compatibility=int((extra<0).sum()),
        **diff(ref,ref.indices(prior),ref.indices(pred))))
    return dict(both=pred)
def score(b,base):return adjust(b,v146(b,base)['separate'])
def reuse(b,base):return adjust(b,np.load(ROOT/'results_v146/decision/separate/scores.npy'))
if __name__=='__main__':write(OUT/'choice.json',choice())
