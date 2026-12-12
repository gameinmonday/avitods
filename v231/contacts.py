"""Sensitivity of the fixed ranking to the value of a contact. No model selection."""
import numpy as np
import pandas as pd
from v231.audit import (dataset, current, ordered, apply, terms, raw, SEEDS, vote, evidence,
                        effects, blend, Blocks, ROOT, OUT, WEIGHTS)

VALUES = {'any_action': (1., 1.), 'official': (1., 3.), 'contact_x10': (1., 10.),
          'contact_only': (0., 1.)}


def day_scores(d, day):
    b, a, z = dataset(day)
    v209 = current(b, a, z)
    v219 = ordered(b, v209, apply(b, v209, terms(b, a, False))['joint'])
    x = np.stack([raw(d, seed, day, min(day, 3)) for seed in SEEDS]).astype(float)
    v222 = vote(b, v219, evidence(b, x), 6)
    v225 = v222 + effects(b, a)['memory']
    grp, item, y = b.d.group, b.d.item, b.d.y.astype(float)
    ix = b.starts[:, None] + np.arange(10)
    mask = ix < (b.starts + b.sizes)[:, None]
    ix[~mask] = 0

    def labels(score):
        order = np.lexsort((item, -score, grp))
        return y[order[ix]] * mask

    ideal = labels(y)
    top = {'99/1': labels(blend(b.d)), 'V209': labels(v209),
           'V222': labels(v222), 'V225': labels(v225)}
    frame = pd.DataFrame(dict(query_index=grp[b.starts], day=day))
    ref = pd.read_csv(ROOT/'results_v225/stack/per_query.csv.gz',
                      float_precision='round_trip').set_index('query_index')
    for scenario, (opening, contact) in VALUES.items():
        def dcg(t):
            return ((t == 1) * opening + (t == 3) * contact) @ WEIGHTS
        denom = dcg(ideal)
        eligible = denom > 0
        for model, t in top.items():
            value = dcg(t) / np.where(eligible, denom, 1.)
            if scenario == 'official' and model in ('99/1', 'V225'):
                field = 'blend99' if model == '99/1' else 'memory'
                expected = ref.loc[frame.query_index[eligible], field]
                np.testing.assert_allclose(value[eligible], expected, rtol=0., atol=2.e-15)
            frame.loc[eligible, model + ' ' + scenario] = value[eligible]
            if scenario == 'contact_only':
                rank = (t == 3) / np.arange(1, 11)
                frame.loc[eligible, model + ' contact_mrr10'] = rank.max(axis=1)[eligible]
                for k in (1, 3, 5, 10):
                    frame.loc[eligible, model + f' contact_hit{k}'] = (rank[:, :k].max(axis=1) > 0)[eligible].astype(float)
    print('Day', day, 'contact queries', int(eligible.sum()), flush=True)
    return frame


def run():
    d = Blocks('train')
    t = pd.concat([day_scores(d, day) for day in range(5)], ignore_index=True)
    comp = pd.read_csv(ROOT/'results_v21/audit/clusters.csv.gz',
                       usecols=['day', 'query_index', 'component']).set_index('query_index')
    eligible = t['99/1 official'].notna()
    t = t.loc[eligible].copy()
    t['component'] = comp.loc[t.query_index, 'component'].to_numpy()
    assert len(t) == 31292 and t['99/1 contact_only'].count() == 1383
    rows = []
    for period, group in [('all', t), ('late', t[t.day >= 3]), *t.groupby('day')]:
        for scenario in [*VALUES, 'contact_mrr10', 'contact_hit1', 'contact_hit3',
                         'contact_hit5', 'contact_hit10']:
            sub = group.dropna(subset=['V225 ' + scenario])
            blocks = pd.factorize(pd.MultiIndex.from_frame(sub[['day', 'component']]))[0]
            for ref in ['99/1', 'V209', 'V222']:
                a = sub['V225 ' + scenario].to_numpy()
                b = sub[ref + ' ' + scenario].to_numpy()
                delta = a - b
                n = len(delta)
                r = np.bincount(blocks, weights=delta - delta.mean())
                se = np.sqrt((r @ r) * len(r) / (len(r) - 1)) / n
                rows.append(dict(period=period, scenario=scenario, baseline=ref, n=n,
                                 v225=a.mean(), reference=b.mean(), delta=delta.mean(),
                                 low95=delta.mean() - 1.96 * se, high95=delta.mean() + 1.96 * se,
                                 wins=int((delta > 1e-14).sum()), losses=int((delta < -1e-14).sum())))
    f = pd.DataFrame(rows)
    f.to_csv(OUT/'contacts.csv', index=False)
    print(f[(f.period == 'all') & (f.baseline == '99/1')].round(6).to_string(index=False))


if __name__ == '__main__':
    run()
