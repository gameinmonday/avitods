"""Incremental comparisons with any reference evaluated by V233."""
import numpy as np
import pandas as pd
from v233.base import original, ci


def changes(folder, names, prior, key, label):
    def load(f, prefix='per_query'):
        return pd.read_csv(f/(prefix+'.csv.gz'), float_precision='round_trip').set_index('query_index')
    t = load(folder)
    old = load(prior).loc[t.index]
    assert len(t) == 31292 and t.index.is_unique and (old.day == t.day).all()
    t['ref'] = old[key]
    t['component'] = original().set_index('query_index').loc[t.index, 'component']
    rows = []
    def evaluate(tag, f):
        groups = pd.MultiIndex.from_frame(f[['day','component']])
        for k in names:
            d = (f[k]-f.ref).to_numpy()
            c = ci(d, np.ones(len(d)), groups)
            rows.append(dict(period=str(tag), model=k, n=len(f), candidate=f[k].mean(),
                        reference=f.ref.mean(), delta=c['mean'], low95=c['ci95'][0], high95=c['ci95'][1],
                        weighted_delta=np.average(d, weights=f.pooled_odds.clip(.2,5.)),
                        wins=int((d>1.e-14).sum()), losses=int((d< -1.e-14).sum())))
    for tag, f in [*t.groupby('day'), ('all', t), ('early', t[t.day < 3]), ('late', t[t.day >= 3]),
                   ('contacts', t[t.n_contacts > 0]),
                   *[(f'd3_{i}', v) for i, v in t[t.day == 3].groupby('fold')]]:
        evaluate(tag, f)
    g = load(folder, 'gap_query')
    ref = load(prior, 'gap_query').loc[g.index]
    assert len(g) == 6397 and np.all(t.loc[g.index,'day'] == 4)
    for k in ['day', 'component', 'pooled_odds']:
        g[k] = t.loc[g.index, k]
    g['ref'] = ref[key]
    evaluate('gap', g)
    table = pd.DataFrame(rows)
    table.to_csv(folder/f'vs_{label}.csv', index=False)
    act = pd.read_csv(folder/'actions.csv')
    base = pd.read_csv(prior/'actions.csv')
    ref = base[base.name == key].set_index('day')
    act = act[act.name.isin(names)].copy()
    for col in ['weighted_opens', 'weighted_contacts', 'open_slots', 'contact_slots']:
        act[col] -= act.day.map(ref[col])
    act.to_csv(folder/f'actions_vs_{label}.csv', index=False)
    print(label, table.pivot(index='model', columns='period', values='delta')[
        ['0','1','2','3','4','all','late','gap']].mul(1.e6).round(1), flush=True)
    return table
