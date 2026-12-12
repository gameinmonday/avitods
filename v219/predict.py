"""Reproduce the V219 joint permutation on a V209 score vector. No submission files."""
import argparse
from types import SimpleNamespace as NS
from v204.fit import ROOT,cache,np,pd,FEATURES,blocks,ptr,digest,json
from v219.prepare import OUT as HOME,KINDS,FLAGS,function
from v198.slate import rerank
from v206.decision import (ordered,middle,reference,vector_sha,KEYS,TYPES,
       PackingReference,diff,write)

OUT=HOME/'test'
WEIGHTS=reference(209,'learn/weights.json')
PRIOR=reference(209,'decision/joint/export.json')
SOURCES=['v204/fit.py','v204/pairs.cpp','v219/prepare.py','v219/graph.cpp',
         'v180/context.py','v198/slate.py','v206/decision.py']

def choice():
    receipt=json.loads(PRIOR.read_text())
    return dict(selected='joint',sha256=digest(ROOT/'v219/predict.py'),
        source_sha256={k:digest(ROOT/k) for k in SOURCES},
        prior=receipt['score_vector_sha256'],prior_packed=receipt['packed_sha256'],
        weights_sha256=digest(WEIGHTS),
        rule='Use V209 joint continuous scores. Triad only inside its ten. Reassign previous score magnitudes. Reorder places 4 through 10 with the distant-triangle correction. Preserve the original magnitudes again.')

def features():
    config=json.loads(WEIGHTS.read_text())
    for p,h in config['inputs'].items():assert digest(ROOT/p)==h,p
    assert config['fields']==FEATURES+['intercept']
    receipt=reference(209,'decision/choice.json')
    if receipt.exists():assert digest(WEIGHTS)==json.loads(receipt.read_text())['weights_sha256']
    beta=np.ascontiguousarray(config['weights'],dtype=np.float64)
    assert beta.shape==(49,) and np.isfinite(beta).all()
    HOME.mkdir(exist_ok=True,parents=True)
    fn=function()
    n=len(cache('g','test'))
    x=np.zeros((n,len(KINDS)),dtype=np.uint16)
    for sl,d,g,args in blocks('test'):
        use=np.zeros(len(g),dtype=np.int32)
        assert fn(*args,ptr(use),ptr(beta),ptr(x[sl]))==0
    return x

def adjustments(x,a):
    def hit(key,flag='any'):
        return (x[:,KINDS.index(key)]&(1<<FLAGS.index(flag)))!=0
    close=.20*hit('narrow')+.10*hit('narrow','cheaper')
    triad=np.maximum(.30*hit('near_fan'),close)
    remote=.15*hit('far_fold','high')
    unseen=a[:,8]==0
    return -triad*unseen,-remote*unseen

def stages(b,a,s,x):
    assert s.shape==(len(a),) and np.isfinite(s).all()
    np.testing.assert_array_equal(b.d.rows,np.arange(len(a)))
    np.testing.assert_array_equal(b.d.group,cache('g','test'))
    np.testing.assert_array_equal(b.d.item,cache('item','test'))
    np.testing.assert_array_equal(a[:,8],cache('X','test')[:,8])
    near,far=adjustments(x,a)
    first=ordered(b,s,rerank(b,s,near))
    last=middle(b,first,far)
    return first,last

def test(b,a,s):
    """Return scores in the original row order. User history is read from a."""
    return stages(b,a,s,features())[1]

def compare_research(b,a,s,x,pred):
    from v219.rules import shifts
    from v219.distant import distant
    from v219.graph import apply
    unseen=a[:,8]==0
    far=distant(x,unseen)
    want=shifts(x,unseen)['triad'],far['remote'],far['uncoupled']
    for actual,exp in zip(adjustments(x,a),want[:2],strict=True):
        np.testing.assert_array_equal(actual,exp)
    ranks=apply(b,s,want)['joint']
    np.testing.assert_array_equal(ordered(b,s,ranks),pred)

def main(research=False):
    recipe=choice()
    source=ROOT/'results_v209/decision/joint/scores.npy'
    assert digest(source)==recipe['prior']
    s=np.load(source)
    assert vector_sha(s)==recipe['prior']
    a=cache('X','test')
    day=cache('day','test')
    g=cache('g','test')
    uid=cache('item','test')
    starts=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
    b=NS(starts=starts,sizes=np.diff(np.r_[starts,len(g)]),d=NS(group=g,item=uid,rows=np.arange(len(g)),name='test'))
    x=features()
    first,pred=stages(b,a,s,x)
    if research:compare_research(b,a,s,x,pred)
    ref=PackingReference(pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS])
    np.testing.assert_array_equal(ref.groups,g)
    np.testing.assert_array_equal(ref.positions,uid)
    initial,triad,final=map(ref.indices,[s,first,pred])
    total=diff(ref,initial,final)
    assert total['changed_top10_set']==0
    def order(v):return np.lexsort((uid,-v,g))
    i,j,k=map(order,[s,first,pred])
    rank=np.arange(len(g))-np.repeat(b.starts,b.sizes)
    np.testing.assert_array_equal(i[rank>=10],k[rank>=10])
    np.testing.assert_array_equal(j[rank<3],k[rank<3])
    np.testing.assert_array_equal(s[i],pred[k])
    changed=np.logical_or.reduceat(pred!=s,b.starts)
    assert int(changed.sum())==total['changed_top10_order']
    by_day={str(d):dict(queries=int((changed&(day[starts]==d)).sum()),rows=int(((pred!=s)&(day==d)).sum())) for d in np.unique(day)}
    near,far=adjustments(x,a)
    coverage=dict(triad=int((near!=0).sum()),remote=int((far!=0).sum()),joint=int(((near!=0)|(far!=0)).sum()))
    result=dict(prior_packed_sha256=recipe['prior_packed'],prior_scores_sha256=recipe['prior'],
        rows=len(s),queries=len(starts),verified_positions=len(final),affected_searches=int(changed.sum()),
        changed_scores=int((s!=pred).sum()),by_day=by_day,coverage=coverage,
        first=diff(ref,initial,triad),second=diff(ref,triad,final),unchanged_after10=True,unchanged_score_scale=True,
        unchanged_top3_second_stage=True,**total)
    OUT.mkdir(exist_ok=True,parents=True)
    write(OUT/'choice.json',recipe)
    write(OUT/'vs_v209.json',result)
    path=OUT/'scores.npy'
    np.save(path,pred,allow_pickle=False)
    assert digest(path)==vector_sha(pred)
    receipt=dict(score_vector_sha256=digest(path),graph_sha256=vector_sha(x),choice_sha256=digest(OUT/'choice.json'),
                 matched_research=research,vs_v209=result)
    write(OUT/'review.json',receipt)
    print(json.dumps(receipt,indent=2),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--check-research',action='store_true',help='Also compare every row to the research-only implementation.')
    main(cli.parse_args().check_research)
