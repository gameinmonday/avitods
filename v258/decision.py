"""Guard the V240 promotions into the top three using discounted contact forecasts."""
from v247.release import ROOT,np,freeze,write,reference,json,sha
from v258.predict import review
from v178.decision import vector_sha,predict as heads
from v240.predict import prepare
from v240.rules import order
from v180.context import ordered

KEY='review'
PRIOR=(248,'penalty')
OUT=ROOT/'results_v258/decision'


def choice():
    sources=['v178/decision.py','v67/export.py','v240/predict.py','v240/rules.py','v180/context.py',
             'v258/predict.py','v258/export.py','v258/decision.py','v6/tiny.py']
    return freeze(258,KEY,PRIOR,sources,
        'Reconsider V240 proposals to promote a row from places 4-10 to 2-3 by its archived price. '
        'Keep them if at least two of three V6 seeds predict no discounted contact loss relative to '
        'a price-capped prefix. Otherwise keep the capped top three and order the rest as in V240. '
        'Apply the identical V235 penalty afterwards.')


def forecast(b):
    ref=json.loads(reference(258,'audit/test.json').read_text())
    path=ROOT/'results_v258/inference/heads.npy'
    if path.exists():
        p=np.load(path)
    else:
        p=heads(b)
        assert vector_sha(p)==ref['forecasts']
        path.parent.mkdir(exist_ok=True,parents=True)
        np.save(path,p)
    assert vector_sha(p)==ref['forecasts']
    return p


def predict(b,old):
    ref=json.loads(reference(258,'audit/test.json').read_text())
    prior=np.load(ROOT/'results_v225/decision/memory/scores.npy')
    assert vector_sha(prior)==ref['prior'] and vector_sha(old)==ref['reference']
    directions=ROOT/'results_v240/test/directions.npy'
    if not directions.is_file():
        _,aux=prepare(b,prior)
        directions.parent.mkdir(exist_ok=True,parents=True)
        np.save(directions,np.rint(aux.discount*10).astype(np.int8))
    assert sha(directions)==ref['demand_int8']
    demand=.10*np.load(directions).astype(float)
    archive=ordered(b,prior,order(b,prior,{'demand':demand})['demand'])
    np.testing.assert_array_equal(archive,np.load(ROOT/'results_v240/decision/demand/scores.npy'))
    penalty=np.where(archive!=old,-.10,0.)
    np.testing.assert_array_equal(archive+penalty,old)
    score=review(b,prior,demand,penalty,forecast(b))
    assert vector_sha(score)==ref['test']['scores_npy_sha256']
    return score


if __name__=='__main__':
    write(OUT/'choice.json',choice())
