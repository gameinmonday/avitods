"""Reproduce V219 on V209, then seven rounds of parallel adjacent comparisons."""
from v209.decision import (ROOT,np,pd,KEYS,TYPES,write,filehash,PackingReference,diff,reference,vector_sha,json,
                           score as previous)
from v219.predict import test as graph
from v203.data import Blocks
from v203.train import Compass,predict,torch
OUT=ROOT/'results_v222/decision'
KEY='six'
SEEDS=[203101,203102,203103,216101,216102,216103,216104]
PRIOR=json.loads(reference(209,'decision/joint/export.json').read_text())
GRAPH=reference(219,'test/review.json')
def weight(seed):return reference(222,f'weights/{seed}.pt')

def choice():
    paths=['v209/decision.py','v209/refit.py','v204/rules.py','v204/pairs.cpp','v204/fit.py','v219/predict.py','v219/prepare.py','v219/graph.cpp',
           'v180/context.py','v198/slate.py','v206/decision.py','v190/tokens.py','v203/data.py','v203/train.py','v203/model.py','v216/seed.py',
           'v222/guard.py','v222/export.py']
    return dict(selected=KEY,sha256=filehash(ROOT/'v222/decision.py'),source_sha256={p:filehash(ROOT/p) for p in paths},
            prior=PRIOR['score_vector_sha256'],prior_packed=PRIOR['packed_sha256'],graph=filehash(GRAPH),
            weights_sha256={str(s):filehash(weight(s)) for s in SEEDS},
            rule='Apply the V219 graph to V209. On positions 4 to 10 only, compare adjacent items in 7 alternating phases. Exchange only if six of seven blends and the mean strictly prefer the exchange. Score = original continuous V219 score + 0.04 times within-list standardized neural logit. Preserve the previous score magnitudes.')

def neural(b):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d=Blocks('test')
    np.testing.assert_array_equal(b.d.group,d.group)
    np.testing.assert_array_equal(b.d.rows,np.arange(len(d.group)))
    logits=[]
    for seed in SEEDS:
        rec=json.loads(reference(216,f'learn/{seed}_5.json').read_text())
        assert rec['source']==filehash(ROOT/'v216/seed.py')
        assert rec['seed']==seed and rec['training']['params']['until']==5
        assert rec['weights']==filehash(weight(seed))
        model=Compass(d.x.shape[1],'edge')
        model.load_state_dict(torch.load(weight(seed),map_location='cpu',weights_only=True))
        out=predict(d,d.rows,model)[:,0].copy()
        assert rec['predictions']['test']==vector_sha(out)
        assert np.isfinite(out).all()
        logits.append(out)
        print('verified network',seed,flush=True)
    return np.array(logits,dtype=float)

def adjacent(b,s,values):
    # Independent batched implementation of v222.guard.vote.
    repeat=lambda r:np.repeat(r,b.sizes)
    def norm(x):
        centered=x-repeat(np.add.reduceat(x,b.starts)/b.sizes)
        dev=np.sqrt(np.add.reduceat(centered**2,b.starts)/b.sizes)
        return np.clip(centered/(.05+repeat(dev)),-3.,3.)
    inc=.04*np.stack([norm(x) for x in values])
    blended=s+inc
    mean=s+inc.mean(axis=0)
    before=np.lexsort((b.d.item,-s,b.d.group))
    after=before.copy()
    for phase in range(7):
        for pos in range(3+phase%2,9,2):
            ix=b.starts[b.sizes>pos+1]+pos
            l,r=after[ix],after[ix+1]
            agree=(blended[:,r]>blended[:,l]).sum(axis=0)>=6
            switch=agree&(mean[r]>mean[l])
            after[ix[switch]]=r[switch]
            after[ix[switch]+1]=l[switch]
    out=np.empty_like(s)
    out[after]=s[before]
    np.testing.assert_array_equal(after,np.lexsort((b.d.item,-out,b.d.group)))
    rank=np.arange(len(s))-repeat(b.starts)
    keep=(rank<3)|(rank>=10)
    np.testing.assert_array_equal(after[keep],before[keep])
    return out

def adjust(b,prior):
    assert vector_sha(prior)==PRIOR['score_vector_sha256']
    a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')
    trusted=graph(b,a,prior)
    receipt=json.loads(GRAPH.read_text())
    assert receipt['score_vector_sha256']==vector_sha(trusted)
    pred=adjacent(b,trusted,neural(b))
    ref=PackingReference(pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS])
    np.testing.assert_array_equal(ref.groups,b.d.group)
    np.testing.assert_array_equal(ref.positions,b.d.item)
    first,mid,last=map(ref.indices,(prior,trusted,pred))
    change=diff(ref,first,last)
    assert change['changed_top10_set']==0 and diff(ref,mid,last)['changed_top1']==0
    active=np.logical_or.reduceat(prior!=pred,b.starts)
    coverage={str(k):dict(queries=int((active&(day[b.starts]==k)).sum()),rows=int(np.count_nonzero((prior!=pred)&(day==k)))) for k in np.unique(day)}
    write(OUT/'vs_v209.json',dict(prior_packed_sha256=PRIOR['packed_sha256'],prior_scores_sha256=vector_sha(prior),
        affected_searches=int(active.sum()),changed_scores=int((prior!=pred).sum()),by_day=coverage,
        graph=diff(ref,first,mid),networks=diff(ref,mid,last),unchanged_after10=True,unchanged_score_scale=True,**change))
    return {KEY:pred}
def score(b,base):return adjust(b,previous(b,base)['joint'])
def reuse(b,base):
    path=ROOT/'results_v209/decision/joint/scores.npy'
    assert filehash(path)==PRIOR['score_vector_sha256']
    return adjust(b,np.load(path))
if __name__=='__main__':write(OUT/'choice.json',choice())
