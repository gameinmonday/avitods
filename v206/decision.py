"""Preserve V201's score scale and change only positions four through ten."""
from v201.decision import (ROOT,np,pd,KEYS,TYPES,write,filehash,PackingReference,diff,reference,vector_sha,json,
                           ordered,score as previous)
from v196.history import side
OUT=ROOT/'results_v206/decision'
KEY='middle'
PRIOR=json.loads(reference(201,'decision/follow/export.json').read_text())

def choice():
    paths=['v201/decision.py','v201/sequence.py','v196/history.py','v180/context.py','v206/export.py']
    return dict(selected=KEY,sha256=filehash(ROOT/'v206/decision.py'),source_sha256={p:filehash(ROOT/p) for p in paths},
            prior=PRIOR['score_vector_sha256'],prior_packed=PRIOR['packed_sha256'],
            rule='Preserve V201 outside positions 4..10. For each eligible unseen offer, x=tanh(log(price/median)/.25), B=mean sign(median-other_price) among other unseen peers, W the pCTR-weighted mean. Apply clip(.10*x*B+clip(.60*x*(B-W),-.20,.20),-.25,.25) inside the band and reassign sorted V201 magnitudes to those positions.')

def correction(b,a):
    d=side(b,a)
    x=np.tanh(d['log']/.25)
    gap=np.clip(.60*x*(d['bias']-d['weighted']),-.20,.20)
    delta=np.zeros(len(a))
    delta[d['pos']]=np.clip(.10*x*d['bias']+gap,-.25,.25)
    assert np.isfinite(delta).all() and not np.any(delta[a[:,8]>0])
    return delta

def middle(b,prior,delta):
    def order(v):return np.lexsort((b.d.item,-v,b.d.group))
    rank=np.arange(len(prior))-np.repeat(b.starts,b.sizes)
    before=order(prior)
    inside=(rank>=3)&(rank<10)
    take=before[inside]
    after=before.copy()
    after[inside]=take[np.lexsort((b.d.item[take],-(prior[take]+delta[take]),b.d.group[take]))]
    target=np.empty_like(prior)
    target[after]=-rank
    pred=ordered(b,prior,target)
    np.testing.assert_array_equal(order(pred),after)
    np.testing.assert_array_equal(before[~inside],after[~inside])
    np.testing.assert_array_equal(pred[after],prior[before])
    return pred

def adjust(b,prior):
    assert vector_sha(prior)==PRIOR['score_vector_sha256']
    a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    np.testing.assert_array_equal(b.d.group,np.load(ROOT/'cache/g_test.npy',mmap_mode='r'))
    np.testing.assert_array_equal(b.d.rows,np.arange(len(a)))
    delta=correction(b,a)
    pred=middle(b,prior,delta)
    ref=PackingReference(pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS])
    np.testing.assert_array_equal(ref.groups,b.d.group)
    np.testing.assert_array_equal(ref.positions,b.d.item)
    first,last=map(ref.indices,(prior,pred))
    change=diff(ref,first,last)
    assert change['changed_top10_set']==change['changed_top1']==0
    active=np.logical_or.reduceat(prior!=pred,b.starts)
    coverage={str(k):dict(queries=int((active&(day[b.starts]==k)).sum()),rows=int(np.count_nonzero((prior!=pred)&(day==k)))) for k in np.unique(day)}
    write(OUT/'vs_v201.json',dict(prior_packed_sha256=PRIOR['packed_sha256'],prior_scores_sha256=vector_sha(prior),
        affected_searches=int(active.sum()),changed_scores=int((prior!=pred).sum()),by_day=coverage,
        unchanged_top3=True,unchanged_after10=True,unchanged_score_scale=True,**change))
    return {KEY:pred}

def score(b,base):
    return adjust(b,previous(b,base)['follow'])

def reuse(b,base):
    path=ROOT/'results_v201/decision/follow/scores.npy'
    assert filehash(path)==PRIOR['score_vector_sha256']
    return adjust(b,np.load(path))

if __name__=='__main__':write(OUT/'choice.json',choice())
