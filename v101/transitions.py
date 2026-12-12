"""Interpolate the V24 and V25 experts with continuous odds, keeping V81's later corrections fixed."""
from v82.protect import ROOT,baseline,write,changes,np,evaluate
from v28.common import restore
OUT=ROOT/'results_v101/transitions'
NAMES=['smooth','all_pairs','all_repeat','soft_majority']
SPEC=dict(primary='smooth',baseline='V81',
  plan='V98 D0 -> D4 favoured applying the weighted pairwise expert globally. In the V81 context re-evaluate on all 5 historical dates with the V27 odds. Smooth with the balanced prior posterior that the search was from train, 1/(1+odds). D0 and D1 keep V81. Controls: both extremes and a halfway step from hard routing towards this posterior.',
  risk='Hypothesis developed after viewing D4. Require D2, D3, at least three D3 folds, D4, late, all, reweighted all and late positive before considering a further stress check. No change in earlier dates, no claim of a new holdout.')
def adjust(v27,v24,v25,ratio):
    assert np.all(ratio>0) and np.all(np.isfinite(ratio))
    np.testing.assert_array_equal(v27,np.where(ratio<1,v24,v25))
    step=(1./(1.+ratio)-(ratio<1).astype(float))*(v24-v25)
    return dict(smooth=step,all_pairs=v24-v27,all_repeat=v25-v27,soft_majority=.5*step)
def variants(b,a,base,v):
    z,_=baseline(b,a,base,v)
    w=z+changes(b.d.group,a)[0]['two_days']
    ds=adjust(*restore(b)[:4])
    return dict(v67=z,v81=w,**{k:w+d for k,d in ds.items()})
if __name__=='__main__':evaluate('v101/transitions.py',SPEC,variants,OUT,NAMES)
