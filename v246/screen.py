"""D0–2 only. Fit temperature then measure omitted variable score statistics."""
from scipy.optimize import brentq
from v233.base import ROOT, np, pd, dataset, current, PreparedNDCG
from v246.density import signals
OUT = ROOT / 'results_v246/early'


def score(b, s, features, day, extra=None):
    rows = []
    m = PreparedNDCG(b.d.group, b.d.item, b.d.y)
    group = np.repeat(np.arange(len(b.starts)), b.sizes)
    order = np.lexsort((b.d.item, -s, b.d.group))
    rank = np.empty(len(s), int)
    rank[order] = np.arange(len(order)) - b.starts[group]
    gain = m.y / np.maximum(m.ideal[group], 1.)
    def total(v):
        return np.add.reduceat(v, b.starts)
    for k in (3, 10, 25, 100):
        use = rank < k
        if extra is not None:
            use &= extra
        target = gain * use
        weight = total(target)
        def error(alpha):
            y = np.exp((s - np.maximum.reduceat(s, b.starts)[group]) * alpha) * use
            p = y / np.maximum(total(y)[group], 1.e-20)
            return p, target - p * weight[group]
        alpha = brentq(lambda a: (error(a)[1]*s).sum(), .0, 10.)
        prob, residual = error(alpha)
        centered = s - total(s*prob)[group]
        mass = prob * weight[group]
        for name, value in features.items():
            w = np.nan_to_num(value)
            f = w - total(w*prob)[group]
            slope = (f * centered * mass).sum() / (centered**2 * mass).sum()
            f = f - slope*centered
            num = total(f*residual)
            score_sum = num.sum()
            model_var = (f**2 * mass).sum()
            rows.append(dict(day=day, k=k, name=name, alpha=alpha, n=int((weight>0).sum()),
                             score=score_sum, info=model_var, var=float(num@num),
                             z=score_sum/np.sqrt(1.e-16+num@num),
                             beta=score_sum/max(model_var,1.e-16), level=(target*w).sum()))
    return rows


def summary(rows, out=OUT):
    out.mkdir(exist_ok=True, parents=True)
    t = pd.DataFrame(rows)
    t.to_csv(out/'screen.csv', index=False)
    g = t.groupby(['k','name'])[['score','info','var','level']].sum()
    g['z'] = g.score/np.sqrt(1.e-16+g['var'])
    g['beta'] = g.score/g['info'].clip(lower=1.e-16)
    g['agreement'] = t.groupby(['k','name']).z.agg(lambda v: abs(np.sign(v).sum()))
    g.reset_index().to_csv(out/'all.csv', index=False)
    return g


if __name__ == '__main__':
    rows = []
    for day in (0,1,2):
        b,a,z = dataset(day)
        s = current(b,a,z)
        rows.extend(score(b,s,signals(b,a),day))
    g = summary(rows)
    print(g.loc[g.z.abs().nlargest(16).index,['z','beta','agreement','level']].round(4))
