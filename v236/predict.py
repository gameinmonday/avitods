"""Public V236 majority order. Inputs are continuous scores, price offsets and V6 forecasts."""
import numpy as np


def majority(b, scores, penalty, prob):
    """Return one vector of negative ranks starting at 0 in each display.

    prob is the stack of V6 class probabilities (3, rows, 3) in class order
    skip, opening, contact. The price adjustment is V235 penalty in V225 units.
    """
    assert scores.shape == penalty.shape == b.d.item.shape
    assert np.isfinite(scores).all() and np.isin(penalty,[0.,-.10]).all()
    assert prob.shape == (3,len(scores),3)
    np.testing.assert_allclose(prob.sum(axis=2),1.,atol=2.e-6,rtol=0.)
    old = np.lexsort((b.d.item, -scores, b.d.group))
    target = np.lexsort((b.d.item, -(scores+penalty), b.d.group))
    active = np.logical_or.reduceat(old != target,b.starts)
    order = old.copy()
    weights = 1./np.log2(2.+np.arange(10))
    for start,length in zip(b.starts[active],b.sizes[active]):
        sl = slice(start,start+length)
        before, proposal = old[sl],target[sl]
        others = set(proposal[3:10])
        tail = set(proposal[10:])
        reduced = np.array([*proposal[:3],*[i for i in before if i in others],
                            *[i for i in before if i in tail]])
        n = min(10,length)
        moved = prob[:,proposal[:n],2].astype(float) - prob[:,reduced[:n],2].astype(float)
        votes = np.count_nonzero(moved @ weights[:n] >= -1.e-15)
        order[sl] = proposal if votes >= 2 else reduced
    rank = np.empty(len(scores),dtype=np.float64)
    rank[order] = np.repeat(b.starts,b.sizes)-np.arange(len(order))
    return rank


def test(b, a, scores, prob):
    """Standalone majority inference, from raw test CSV and the previous model outputs."""
    from v235.predict import test as prices
    return majority(b,scores,prices(b,a)["penalty"],prob)
