"""Reproduce the contact-protected, day-normalized three-seed blend from frozen weights."""
from v247.release import ROOT,np,freeze,write,reference,json,sha
from v258.decision import forecast
from v178.decision import vector_sha
from v203 import train as fit
from v253.fit import SEEDS,Calibrated,CACHE
from v252.warp import build
from v203.check import zscore
from v222.guard import vote
from pathlib import Path
import torch

KEY='allow'
PRIOR=(258,'review')
OUT=ROOT/'results_v263/decision'


def weight(seed):
    file=ROOT/f'v263/reference/weights/augment_{seed}_h5.pt'
    return file if file.exists() else CACHE/file.name


def choice():
    sources=['v178/decision.py','v190/tokens.py','v203/model.py','v203/data.py','v203/train.py',
             'v203/check.py','v222/guard.py','v252/warp.py','v253/fit.py','v258/decision.py',
             'v263/stack.py','v263/decision.py','v263/export.py']
    r=freeze(263,KEY,PRIOR,sources,
        'On V258 ranks 4 through 10, vote by three separately fitted self-attention networks. '
        'Each score averages predictions at native pCTR and its daily quantile transport. '
        'Add .04 times the within-slate standardized score. Require at least two votes plus their '
        'mean for each exchange. Require at least one of the three V6 forecasts to support the '
        'resulting total discounted contact utility, otherwise retain the V258 order.')
    r['weights']={str(seed):sha(weight(seed)) for seed in SEEDS}
    return r


def neural(b):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    build('test')
    test=json.loads(reference(252,'transport/test.json').read_text())
    observed=json.loads((ROOT/'results_v252/transport/test.json').read_text())
    assert test==observed
    d=Calibrated('test')
    np.testing.assert_array_equal(b.d.group,d.group)
    np.testing.assert_array_equal(b.d.rows,np.arange(len(d.group)))
    logits=[]
    for seed in SEEDS:
        key=f'augment_{seed}_h5'
        meta=json.loads(reference(253,f'fit/{key}.json').read_text())
        assert sha(weight(seed))==meta['hashes'][key+'.pt']
        for src,h in meta['params']['source'].items():
            assert sha(ROOT/src)==h
        net=fit.Compass(d.x.shape[1],'edge')
        net.load_state_dict(torch.load(weight(seed),map_location='cpu',weights_only=True))
        both=[]
        for rate in [1.,0.]:
            d.rate=rate
            both.append(fit.predict(d,d.rows,net)[:,0].copy())
        values=np.column_stack(both)
        assert np.isfinite(values).all()
        assert vector_sha(values)==meta['hashes'][key+'_test.npy']
        logits.append(.04*zscore(b,values.astype(float).mean(1)))
        print('verified two pCTR scales',seed,flush=True)
    return np.stack(logits)


def protect(b,prior,candidate,prob,passes):
    old=np.lexsort((b.d.item,-prior,b.d.group))
    new=np.lexsort((b.d.item,-candidate,b.d.group))
    rank=np.arange(len(prior))-np.repeat(b.starts,b.sizes)
    dk=(rank<10)/np.log2(2.+rank)
    change=(prob[:,new,2].astype(float)-prob[:,old,2].astype(float))*dk
    ok=(np.add.reduceat(change,b.starts,axis=1)>=-1.e-15).sum(0)>=passes
    return np.where(np.repeat(ok,b.sizes),candidate,prior)


def independent(b,prior,signals,prob):
    # Scalar list algorithm for independent verification of every reordered pair.
    order=np.lexsort((b.d.item,-prior,b.d.group))
    result=prior.copy()
    mean=prior+signals.mean(0)
    each=prior[None]+signals
    disc=1./np.log2(2.+np.arange(10))
    for start,length in zip(b.starts,b.sizes):
        before=order[start+3:start+min(10,length)]
        if len(before)<2:continue
        after=list(before)
        for t in range(7):
            for j in range(t%2,len(before)-1,2):
                left,right=after[j],after[j+1]
                if mean[right]>mean[left] and sum(each[:,right]>each[:,left])>=2:
                    after[j],after[j+1]=right,left
        if np.array_equal(after,before):continue
        gain=(prob[:,after,2].astype(float)-prob[:,before,2].astype(float))@disc[3:3+len(before)]
        if gain.max()>=-1.e-15:
            result[after]=prior[before]
    return result


def predict(b,old):
    p=forecast(b)
    x=neural(b)
    score=protect(b,old,vote(b,old,x,2),p,1)
    np.testing.assert_array_equal(score,independent(b,old,x,p))
    return score


if __name__=='__main__':
    write(OUT/'choice.json',choice())
