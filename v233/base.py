"""Checked V225 reference, cached for reproducible downstream comparisons."""
from pathlib import Path
import json
import os
from v210.against import (ROOT, np, pd, original, ci, verify, trial, write, digest,
                          source, compare, observe, PreparedNDCG, reference, ordered,
                          middle, execute, rerank, zscore, current as v209)
from v186.context import dataset
from v216.seed import SEEDS, raw, Blocks
from v222.guard import vote, evidence
from v223.rule import effects
from v219.graph import apply, terms

ANCHOR = ROOT / 'results_v225/stack'
OUT = ROOT / 'results_v233'
CACHE = Path(os.environ.get('AVITO_233', '/dev/shm/avito233'))


def meta(b, a, s, gap=False):
    """Continuous V225 scores from continuous V209 scores."""
    day = int(b.d.name)
    h = 1 if gap else min(day, 3)
    d = None if day else Blocks('train')
    x = np.stack([raw(d, seed, day, h) for seed in SEEDS]).astype(float)
    ref = ordered(b, s, apply(b, s, terms(b, a, gap))['joint'])
    ref = vote(b, ref, evidence(b, x), 6)
    return ref + effects(b, a)['memory']


def prepare():
    CACHE.mkdir(exist_ok=True, mode=0o700, parents=True)
    records = {}
    for key in ['0', '1', '2', '3', '4', 'gap']:
        if key == 'gap':
            b, a, base, m, ok, frame = source('gap')
            prev = reference(b, a, base)
            s = ordered(b, prev, execute(b, a, prev, True)['joint'])
            ref = meta(b, a, s, True)
            assert abs(m.mean(ref) - .3082474116812688) < 1.e-14
        else:
            b, a, z = dataset(int(key))
            s = v209(b, a, z)
            ref = meta(b, a, s)
            verify(b, ref, ANCHOR, 'memory')
        path = CACHE/f'{key}.npy'
        np.save(path, ref)
        records[key] = dict(rows=len(ref), sha256=digest(path))
        print('checked', key, len(ref), flush=True)
    write(OUT/'manifest.json', dict(records=records, base=digest(ANCHOR/'per_query.csv.gz'),
                                   gap=digest(ANCHOR/'gap.csv')))


def read(key):
    path = CACHE/f'{key}.npy'
    rec = json.loads((OUT/'manifest.json').read_text())['records'][key]
    assert digest(path) == rec['sha256']
    return np.load(path).astype(float)


def current(b, a, z):
    s = read(str(b.d.name))
    verify(b, s, ANCHOR, 'memory')
    return s


def paired(folder, names):
    t = pd.read_csv(folder/'per_query.csv.gz', float_precision='round_trip').set_index('query_index')
    r = pd.read_csv(ANCHOR/'per_query.csv.gz', float_precision='round_trip').set_index('query_index').loc[t.index]
    assert (t.day == r.day).all() and len(t) == 31292 and t.index.is_unique
    t['ref'] = r.memory
    t['component'] = original().set_index('query_index').loc[t.index, 'component']
    rows = []
    for day, f in [*t.groupby('day'), ('all', t), ('early', t[t.day < 3]), ('late', t[t.day >= 3]),
                   ('active', t[t.day > 0]), ('contacts', t[t.n_contacts > 0]),
                   *[(f'd3_{i}', q) for i, q in t[t.day == 3].groupby('fold')]]:
        groups = pd.MultiIndex.from_frame(f[['day', 'component']])
        for k in names:
            delta = (f[k] - f.ref).to_numpy()
            c = ci(delta, np.ones(len(f)), groups)
            rows.append(dict(period=str(day), model=k, n=len(f), candidate=f[k].mean(),
                        v225=f.ref.mean(), delta=c['mean'], low95=c['ci95'][0], high95=c['ci95'][1],
                        weighted_delta=np.average(delta, weights=f.pooled_odds.clip(.2, 5.)),
                        wins=int((delta > 1e-14).sum()), losses=int((delta < -1e-14).sum())))
    table = pd.DataFrame(rows)
    table.to_csv(folder/'vs_v225.csv', index=False)
    act = pd.read_csv(folder/'actions.csv')
    base = pd.read_csv(ANCHOR/'actions.csv')
    base = base[base.name == 'memory'].set_index('day')
    act = act[act.name.isin(names)].copy()
    for col in ['weighted_opens', 'weighted_contacts', 'open_slots', 'contact_slots']:
        act[col] -= act.day.map(base[col])
    act.to_csv(folder/'actions_vs_v225.csv', index=False)
    print(table.pivot(index='model', columns='period', values='delta')[
          ['0', '1', '2', '3', '4', 'all', 'late']].mul(1.e6).round(1), flush=True)
    return table


def cold(folder, fn):
    b, a, _, m, ok, frame = source('gap')
    s = read('gap')
    assert abs(m.mean(s) - .3082474116812688) < 1.e-14
    v = observe(b, m, ok, s)
    rows = []
    per = pd.DataFrame(dict(query_index=frame.index.to_numpy(), v225=v[:, 0]))
    for k, x in fn(b, a, s).items():
        y = observe(b, m, ok, x)
        np.testing.assert_allclose(y[:, 0], m.per_query(x)[ok], rtol=0, atol=2.e-15)
        rows.append(compare(k, v, y, frame.component.to_numpy(), frame.pooled_odds.clip(.2, 5.).to_numpy()))
        per[k] = y[:, 0]
    report = pd.DataFrame(rows).rename(columns={'v183': 'v225'})
    report.to_csv(folder/'gap.csv', index=False)
    per.to_csv(folder/'gap_query.csv.gz', index=False)
    print(report[['model', 'ndcg', 'delta', 'low95', 'high95', 'contact_delta']].round(6), flush=True)
    return report


if __name__ == '__main__':
    prepare()
