"""Reproduce the masked V225 reference once, then evaluate new methods on identical rows."""
from v233.base import ROOT, OUT, CACHE, ANCHOR, read, write, digest, np, pd, json, PreparedNDCG
from v200.evaluate import CUTS, COUNT, scenarios, report, stream, compact, source, observe
from v225.checks import factory as v225_factory
from v186.context import dataset, original


def prepare():
    for key in ['gap', 'd3', 'd4']:
        b, a, v183, m, ok, frame = source(key)
        small, ix = compact(b, ok)
        mat = stream(key)
        np.testing.assert_allclose(mat[0], v183, rtol=0, atol=2.e-15)
        fn = v225_factory(b, a, key, ix, small)
        ref = read('gap' if key == 'gap' else key[1])
        metric = PreparedNDCG(small.d.group, small.d.item, b.d.y[ix])
        eligible = metric.ideal > 0
        assert eligible.all()
        path = CACHE/f'{key}_views.npy'
        buf = np.lib.format.open_memmap(path, mode='w+', dtype='float64', shape=(len(mat), len(ix)))
        values = []
        for i, base in enumerate(mat):
            cut = CUTS[(i - 1) % len(CUTS)] if i else 0
            x = fn(base[ix], cut)['memory']
            if i == 0:
                np.testing.assert_allclose(x, ref[ix], rtol=0, atol=3.e-15)
                np.testing.assert_array_equal(np.lexsort((small.d.item, -x, small.d.group)),
                                              np.lexsort((small.d.item, -ref[ix], small.d.group)))
                x = ref[ix]
            buf[i] = x
            values.append(observe(small, metric, eligible, x))
            if i % 10 == 0:
                print(key, i, flush=True)
        buf.flush()
        del buf
        ref_table = pd.read_csv(ANCHOR.parent/f'checks/{key}_masks.csv')
        mask = ref_table[ref_table.model == 'memory'].sort_values('rep')
        summary, reps = scenarios(np.stack(values))
        np.testing.assert_allclose(reps[:, :, 0].mean(1), mask.ndcg, rtol=0, atol=2.e-14)
        write(OUT/f'{key}_views.json', dict(count=len(mat), rows=len(ix), sha256=digest(path),
                                             ndcg=float(summary['test_mix'][:, 0].mean())))
        print('checked', key, flush=True)


def sample(key, factory, folder, names):
    b, a, z = dataset(int(key[-1]) if key != 'gap' else 4)
    m = PreparedNDCG(b.d.group, b.d.item, b.d.y)
    ok = m.ideal > 0
    frame = original().set_index('query_index').loc[m.group_ids[ok]]
    small, ix = compact(b, ok)
    metric = PreparedNDCG(small.d.group, small.d.item, b.d.y[ix])
    path = CACHE/f'{key}_views.npy'
    assert digest(path) == json.loads((OUT/f'{key}_views.json').read_text())['sha256']
    mat = np.load(path, mmap_mode='r')
    assert mat.shape == (1 + COUNT * len(CUTS), len(ix))
    pred = factory(b, a, key, ix, small)
    values = {k: [] for k in ['v183', *names]}
    eligible = metric.ideal > 0
    assert eligible.all()
    expected = pd.read_csv(folder/'per_query.csv.gz' if key != 'gap' else folder/'gap_query.csv.gz',
                           float_precision='round_trip').set_index('query_index').loc[frame.index]
    for i, base in enumerate(mat):
        cut = CUTS[(i - 1) % len(CUTS)] if i else 0
        result = pred(base, cut)
        assert list(result) == names
        for k, s in dict(v183=base, **result).items():
            o = observe(small, metric, eligible, s)
            if not i and k != 'v183':
                np.testing.assert_allclose(o[:, 0], expected[k], atol=2.e-15, rtol=0)
            values[k].append(o)
    return {k: np.stack(v) for k, v in values.items()}, frame


def evaluate(folder, names, factory, keys=('gap', 'd3', 'd4')):
    """factory(b,a,key,ix,small) returns fn(score,cut) returning dict of scores on small.
    score is V225 for the current mask. Recompute any candidate features dependent on views.
    """
    dest = folder.parent/'checks'
    dest.mkdir(exist_ok=True, parents=True)
    data, frames = {}, {}
    for key in keys:
        data[key], frames[key] = sample(key, factory, folder, names)
    for tag in [*keys, *(['late'] if 'd3' in keys and 'd4' in keys else [])]:
        res, rep = report(data, frames, names, ['d3', 'd4'] if tag == 'late' else [tag])
        t = pd.DataFrame(res).rename(columns={'v183': 'v225'})
        r = pd.DataFrame(rep).rename(columns={'v183': 'v225'})
        t.to_csv(dest/f'{tag}.csv', index=False)
        r.to_csv(dest/f'{tag}_masks.csv', index=False)
        print(tag, t[t.scenario == 'test_mix'][['model', 'ndcg', 'delta', 'contact_delta']].round(7),
              r.assign(win=r.delta > 0).groupby('model').win.sum().to_dict(), flush=True)


if __name__ == '__main__':
    prepare()
