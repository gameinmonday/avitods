"""Measure the usefulness of pCTR prediction residuals after V225."""
from v233.base import (current, paired, cold, zscore, rerank, middle, ROOT, trial,
                       write, digest, np, pd, PreparedNDCG, dataset)
from v243.fit import SEEDS, Blocks, load
from v222.guard import vote

OUT = ROOT / 'results_v244/intent'
NAMES = ['joint', 'free', 'inside', 'probability', 'unanimous', 'surprise',
         'penalty', 'typical', 'stable', 'replace', 'single_head']
SPEC = dict(primary='joint', anchor='V225 memory', seeds=SEEDS,
            source={p: digest(ROOT/p) for p in ['v243/model.py', 'v243/fit.py', 'v233/base.py', 'v222/guard.py']},
            rule='A four-prototype network predicts a distribution over ads for each latent intention. '
                 'The title and non-behavioural covariates estimate a Student t pCTR logit distribution '
                 'without any pCTR-derived fields. Use the same .04 within-query standardized logits and '
                 'seven alternating adjacent passes as in V222, requiring two of three votes and the mean. '
                 'Test three votes, probability head, free reranking and inside-only changes. Also test '
                 'the auxiliary innovation and its reverse, intrinsic relevance, innovation with low '
                 'uncertainty, a stand-alone model and an auxiliary probability control. No search for weights.',
            gate='Evaluate pooled D0-2, both later days, D3 parts, weighted and unweighted, '
                 'contribution of direct contacts, D0->4 and history losses before release. Reused dates.')


def decisions(b, s, predictions):
    avg = predictions.mean(0)
    rank, action, shock, intrinsic, scale = avg.T
    z = lambda t: .04*zscore(b, t)
    net = np.stack([z(p[:, 0]) for p in predictions])
    aux = np.stack([z(p[:, 1]) for p in predictions])
    strong = np.repeat(np.add.reduceat(scale, b.starts)/b.sizes, b.sizes)
    anomaly = z(shock)
    return dict(joint=vote(b, s, net, 2), free=s + z(rank),
                inside=rerank(b, s, z(rank)), probability=vote(b, s, aux, 2),
                unanimous=vote(b, s, net, 3), surprise=middle(b, s, anomaly),
                penalty=middle(b, s, -anomaly), typical=middle(b, s, z(intrinsic)),
                stable=middle(b, s, anomaly*(scale < strong)), replace=rank, single_head=action)


def stack(d, day, h):
    return np.stack([load(d, seed, 'joint', day, h) for seed in SEEDS]).astype(float)


def predict(d, b, s, gap=False):
    day = int(b.d.name)
    x = stack(d, day, 1 if gap else min(day, 3))
    return decisions(b, s, x)


def diagnostics(d):
    records = []
    for day, h in [(i, min(i, 3)) for i in range(5)] + [(4, 1)]:
        b, a, _ = dataset(day)
        p = stack(d, day, h)
        m = PreparedNDCG(b.d.group, b.d.item, b.d.y)
        for k, x in zip([*map(str, SEEDS), 'mean'], [*p, p.mean(0)]):
            score, act, deviation, estimate, sd = x.T
            use = d.day == day
            rel = d.x[np.repeat(use, d.sizes), 18].astype(float)/32
            records.append(dict(day=day, history=h, n=int((m.ideal > 0).sum()), seed=k,
                                rank=m.mean(score), auxiliary=m.mean(act), teacher=m.mean(estimate),
                                shock=m.mean(deviation), corr=float(np.corrcoef(estimate, rel)[0, 1]),
                                mean_sd=float(sd.mean())))
    pd.DataFrame(records).to_csv(OUT/'diagnostic.csv', index=False)


if __name__ == '__main__':
    data = Blocks('train')
    trial('v244/intent.py', SPEC, OUT, lambda b, a, z: predict(data, b, current(b, a, z)), NAMES)
    paired(OUT, NAMES)
    cold(OUT, lambda b, a, s: predict(data, b, s, True))
    diagnostics(data)
