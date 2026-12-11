"""Intervene on the 1% micro-model input to the text and cutoff stages; keep downstream residuals frozen."""
from unittest.mock import patch
from v42.returning import ROOT,experiment,Boundary,np
from v45.catalog import variants as catalogue
from v46.protect import against45
from v9.fusion import tiny_scores
from v10.tiny_contacts import probabilities
from evaluate import standardize_by_query
OUT=ROOT/'results_v51/tiny'
WEIGHTS={'none':0.,'half':.005,'more':.015,'double':.02,'five':.05}
SPEC={'primary':'double','sensitivity':WEIGHTS,
 'definition':'Change the original 1% mixture and rerun V12, V15 with the original 8 ballots and tiny predictions. Freeze higher-level adjustments including the V25 repeat network computed at the original blend. A zero score weight still uses tiny decisions at the cutoff. Scale standardized V3 even at zero for comparability.',
 'gate':'Check the two-percent recipe on D3 >=3 of 5 folds, D4, pooled early, unweighted overall and shifted late against fixed V45. Other weights descriptive only.'}
def variants(b,a,base):
    old=catalogue(b,a,base)['catalog']
    d=b.d
    part='test' if d.name=='test' else 'train'
    phrase=np.load(ROOT/f'results_v9/text/phrase_{part}.npy',mmap_mode='r')[d.rows]
    probs=probabilities(d);tiny=tiny_scores(d)
    v3z=standardize_by_query(d.group,d.incumbent)
    tinyz=standardize_by_query(d.group,tiny)
    def predict(w):
        trial=object.__new__(Boundary)
        with patch('v15.metric_boundary.blend_scores',return_value=(1.-w)*v3z+w*tinyz):
            trial.prepare(d.group,d.item,d.incumbent,d.raw,probs,tiny,phrase)
        return trial.predict(.25)[0]
    np.testing.assert_array_equal(predict(.01),base)
    return {name:old+(predict(w)-base) for name,w in WEIGHTS.items()}
if __name__=='__main__':
    experiment('v51/tiny.py',SPEC,variants,OUT)
    against45(OUT,list(WEIGHTS))
