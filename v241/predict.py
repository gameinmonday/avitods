"""Reproduce the double-loss veto from the V240 order, V225 scores and V6 forecasts."""
from pathlib import Path
import numpy as np
from v180.context import ordered
from v241.blocks import proposals,risk,apply
ROOT=Path(__file__).resolve().parents[1]
FORECASTS=['v6/tiny/probs_test.npy','results_v67/bag/seed67031/test.npy','results_v67/bag/seed67049/test.npy']

def protect(b,prior,demand,hp):
    assert prior.shape==demand.shape and hp.shape==(3,len(prior),3)
    assert np.isfinite(hp).all() and (hp>=0).all()
    np.testing.assert_allclose(hp.sum(2),1.,atol=2.e-6,rtol=0.)
    # Recover V240's permutation inside places 2–10. V225 and V240 have
    # identical values at sorted positions on the competition test set.
    plan=proposals(b,prior,demand-prior)
    np.testing.assert_array_equal(ordered(b,prior,plan.proposal),demand)
    reject=(risk(plan,hp)['direct']>2.).sum(axis=0)>=2
    ranks=apply(plan,reject)
    scores=ordered(b,prior,ranks)
    np.testing.assert_array_equal(np.sort(ranks),np.sort(plan.old))
    np.testing.assert_array_equal(scores[plan.old==plan.proposal],demand[plan.old==plan.proposal])
    return scores

def test(b,s):
    """s must be the frozen V240 score vector. The V225 ancestor restores vetoed blocks."""
    prior=np.load(ROOT/'results_v225/decision/memory/scores.npy')
    hp=np.stack([np.load(ROOT/k) for k in FORECASTS])
    return protect(b,prior,s,hp)
