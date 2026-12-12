"""Use the V258 review and the detached V260 self-supervised model family."""
from v247.release import ROOT,np,freeze,write,reference,json,sha
from v178.decision import vector_sha
from v260.fit import SEEDS,Blocks,Transfer,predict as infer,CACHE
from v203.check import zscore
from v222.guard import vote
import torch

KEY='open'
PRIOR=(258,'review')
OUT=ROOT/'results_v267/decision'


def weight(seed):
    file=ROOT/f'v267/reference/weights/detached_{seed}_h5.pt'
    return file if file.exists() else CACHE/file.name


def choice():
    sources=['v178/decision.py','v190/tokens.py','v203/data.py','v203/check.py','v222/guard.py',
             'v243/model.py','v243/fit.py','v260/model.py','v260/fit.py','v267/decision.py','v267/export.py']
    r=freeze(267,KEY,PRIOR,sources,
        'Use V258 with contact review of price promotions. For adjacent exchanges on places 4-10, '
        'require at least two of three V260 attention networks and their mean to prefer the exchange. '
        'Add .04 times the within-query standardized logit from each detached attention model. '
        'Do not apply another contact veto to this step.')
    r['weights']={str(seed):sha(weight(seed)) for seed in SEEDS}
    return r


def neural(b):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d=Blocks('test')
    np.testing.assert_array_equal(b.d.group,d.group)
    np.testing.assert_array_equal(b.d.rows,np.arange(len(d.group)))
    logits=[]
    for seed in SEEDS:
        key=f'detached_{seed}_h5'
        meta=json.loads(reference(260,f'fit/{key}.json').read_text())
        assert sha(weight(seed))==meta['hashes'][key+'.pt']
        for src,h in meta['params']['source'].items():
            assert sha(ROOT/src)==h
        net=Transfer('detached')
        net.load_state_dict(torch.load(weight(seed),map_location='cpu',weights_only=True))
        values=infer(net,d,np.ones(len(d.day),bool))
        assert np.isfinite(values).all()
        assert vector_sha(values)==meta['hashes'][key+'_test.npy']
        logits.append(.04*zscore(b,values[:,0]))
        print('verified detached teacher network',seed,flush=True)
    return np.stack(logits)


def independent(b,prior,signals):
    order=np.lexsort((b.d.item,-prior,b.d.group))
    result=prior.copy()
    mean=prior+signals.mean(0)
    each=prior[None]+signals
    for start,length in zip(b.starts,b.sizes):
        before=order[start+3:start+min(10,length)]
        if len(before)<2:continue
        after=list(before)
        for t in range(7):
            for j in range(t%2,len(before)-1,2):
                left,right=after[j],after[j+1]
                if mean[right]>mean[left] and sum(each[:,right]>each[:,left])>=2:
                    after[j],after[j+1]=right,left
        result[after]=prior[before]
    return result


def predict(b,old):
    x=neural(b)
    score=vote(b,old,x,2)
    np.testing.assert_array_equal(score,independent(b,old,x))
    return score


if __name__=='__main__':
    write(OUT/'choice.json',choice())
