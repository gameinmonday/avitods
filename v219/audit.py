"""Research-only test replay using the Python checker and independent sorting."""
from types import SimpleNamespace as NS
from v219.predict import (OUT,ROOT,WEIGHTS,PRIOR,features,adjustments,cache,vector_sha,json,write,
                          KINDS,FLAGS,np,digest)
from v219.verify import matrix
from v209.verify import raw_batches,permutations

def verify():
    receipt=json.loads((OUT/'review.json').read_text())
    x=features()
    assert vector_sha(x)==receipt['graph_sha256']
    coeff=np.array(json.loads(WEIGHTS.read_text())['weights'])
    a=cache('X','test');g=cache('g','test')
    queries=rows=0
    for sl,st,row,d,frame in raw_batches('test'):
        q=g[sl][st[:-1]]
        rare=np.logical_or.reduceat(x[sl,KINDS.index('near_fan')]!=0,st[:-1])
        for r in np.flatnonzero((q%29==13)|rare):
            lo,hi=st[r:r+2]
            take=slice(lo,hi)
            titles=frame.title.to_numpy()[take]
            age,price,loc=(frame[col].to_numpy(dtype=np.float32)[take] for col in ['item_age_days','price','location_id'])
            parsed=matrix(titles,age,price,loc,coeff)
            for (key,flag),val in parsed.items():
                chk=(x[sl][take,KINDS.index(key)]&(1<<FLAGS.index(flag)))!=0
                np.testing.assert_array_equal(chk,val)
            queries+=1;rows+=hi-lo
    source=ROOT/'results_v209/decision/joint/scores.npy'
    assert digest(source)==json.loads(PRIOR.read_text())['score_vector_sha256']
    s=np.load(source)
    offsets=adjustments(x,a)
    _,_,_,_,_,score=permutations(g,s,*offsets)
    np.testing.assert_array_equal(score,np.load(OUT/'scores.npy'))
    assert vector_sha(score)==receipt['score_vector_sha256']
    info=dict(sampled_queries=queries,sampled_rows=int(rows),checked_boolean_values=int(rows)*28,
             all_test_scores_match_independent_replay=True,rows=len(s),scores_sha256=vector_sha(score),
             audit_sha256=digest(ROOT/'v219/audit.py'),matrix_sha256=digest(ROOT/'v219/verify.py'))
    write(OUT/'audit.json',info)
    print(info,flush=True)
if __name__=='__main__':verify()
