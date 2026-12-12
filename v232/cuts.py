"""Small targeted disagreements with V225 at the two largest discount jumps."""
from pathlib import Path
import numpy as np
import pandas as pd
from v210.against import (ROOT, current, cold, paired, trial, write, digest, PreparedNDCG,
                          verify, ordered, original, ci, zscore)
from v216.seed import SEEDS, raw, Blocks
from v222.guard import vote, evidence
from v223.rule import effects
from v219.graph import apply, terms
from v229.matched import predict as tree
from v176.guard import heads

OUT = ROOT / 'results_v232' / 'cuts'
NAMES = ['both', 'winner', 'cut', 'contact', 'strict', 'plurality']
SPEC = dict(primary='both', anchor='V225 memory',
    source={p: digest(ROOT/p) for p in ['v222/guard.py', 'v219/graph.py', 'v223/rule.py',
                                         'v229/matched.py', 'v70/consensus.py']},
    rule='Compare only 1/2 and 10/11 after V225. The challenger must win against the incumbent after each of three independent score corrections: .04 z of average network logit, LightGBM, and log macro tiny expected linear gain. Use the existing .04 and standardization from V222. Compare single-boundary controls, majority tiny contact support, all seeds, and two of three families.',
    gate='At least three D3 parts, positive for D0-2 pooled, D3 and D4, weighted and unweighted all and late, D0-to-4 and direct contacts all and late against V225. Exploratory, all days previously used.')


def exchange(b, base, network, booster, tiny):
    order = np.lexsort((b.d.item, -base, b.d.group))
    result = {k: base.copy() for k in NAMES}
    scores = tiny[:, :, 1].astype(float) + 3. * tiny[:, :, 2].astype(float)
    expected = np.log(np.maximum(scores.mean(0), 1.e-12))
    three = np.stack([zscore(b, col) for col in [network.mean(0), booster, expected]])
    individual = np.stack([zscore(b, col) for col in np.vstack(
        [network, np.log(np.maximum(scores, 1.e-12))])])
    for k in (1, 10):
        p = b.starts[b.sizes > k] + k
        left, right = order[p - 1], order[p]
        margin = base[left] - base[right]
        def beats(net):
            return .04 * (net[:, right] - net[:, left]) > margin[None, :]
        agreement = beats(three).sum(0)
        both = agreement == 3
        support = (tiny[:, right, 2] > tiny[:, left, 2]).sum(0)
        keep = dict(both=both, winner=both & (k == 1), cut=both & (k == 10),
                    contact=both & (support >= 2), strict=both & beats(individual).all(0),
                    plurality=(agreement >= 2))
        for name, enabled in keep.items():
            i, j = left[enabled], right[enabled]
            result[name][i] = base[j]
            result[name][j] = base[i]
    return result


def predict(d, b, a, anchor, gap=False):
    day = int(b.d.name)
    h = 1 if gap else min(day, 3)
    x = np.stack([raw(d, seed, day, h) for seed in SEEDS]).astype(float)
    prior = ordered(b, anchor, apply(b, anchor, terms(b, a, gap))['joint'])
    ref = vote(b, prior, evidence(b, x), 6) + effects(b, a)['memory']
    if not gap:
        verify(b, ref, ROOT/'results_v225/stack', 'memory')
        prob = heads(b)
    else:
        metric = PreparedNDCG(b.d.group, b.d.item, b.d.y)
        assert abs(metric.mean(ref) - .3082474116812688) < 1.e-14
        path = Path('/tmp/gap98')
        np.testing.assert_array_equal(b.d.rows, np.load(path/'provenance/test_rows.npy'))
        prob = np.stack([np.load(path/f'gap_networks/{s}.npy') for s in (20262, 67031, 67049)])
    np.testing.assert_allclose(prob.sum(2), 1., atol=2.e-6, rtol=0.)
    methods = exchange(b, ref, x, tree(d, day, h), prob)
    out = {}
    for k, s in methods.items():
        moved = np.add.reduceat((ref != s).astype(int), b.starts)
        assert np.isin(moved, [0, 2, 4]).all()
        out[k] = dict(changed=int((moved > 0).sum()), pairs=int(moved.sum() // 2))
    write(OUT/('gap_moves.json' if gap else f'moves_{day}.json'), out)
    print(day, gap, out, flush=True)
    return methods
def report():
    t=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    t['ref']=pd.read_csv(ROOT/'results_v225/stack/per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[t.index,'memory']
    t['component']=original().set_index('query_index').loc[t.index,'component']
    rows=[]
    for d,f in [*t.groupby('day'),('all',t),('early',t[t.day<3]),('late',t[t.day>=3]),('contacts',t[t.n_contacts>0]),*[(f'd3_{i}',s) for i,s in t[t.day==3].groupby('fold')]]:
        groups=pd.MultiIndex.from_frame(f[['day','component']])
        for k in NAMES:
            delta=(f[k]-f.ref).to_numpy()
            c=ci(delta,np.ones(len(f)),groups)
            rows.append(dict(period=str(d),model=k,n=len(f),candidate=f[k].mean(),v225=f.ref.mean(),delta=c['mean'],low95=c['ci95'][0],high95=c['ci95'][1],weighted_delta=np.average(delta,weights=f.pooled_odds.clip(.2,5.)),wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'vs_v225.csv',index=False)
    print(table.pivot(index='model',columns='period',values='delta')[['0','1','2','3','4','all','late']].mul(1.e6).round(1),flush=True)
if __name__=='__main__':
    d=Blocks('train')
    trial('v232/cuts.py',SPEC,OUT,lambda b,a,z:predict(d,b,a,current(b,a,z)),NAMES)
    paired(OUT,NAMES)
    report()
    cold(OUT,lambda b,a,s:predict(d,b,a,s,True))
