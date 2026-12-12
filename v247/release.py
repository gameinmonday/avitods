"""Reproducible append-only ranking stages after V225."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pandas as pd
from v15.metric_submit import (PackingReference, diff, export_files, KEYS, TYPES, sha)
from v19.bench import ROOT, write

FILES = {'scores.npy': 'score_vector_sha256', 'submission.csv': 'csv_sha256',
         'submission.csv.gz': 'csv_gz_sha256', 'submission-top10.txt': 'packed_sha256'}


def reference(v, name):
    """Prefer the committed source for clean builds and the local snapshot for research."""
    files = [ROOT / f'v{v}/reference' / name, ROOT / f'results_v{v}' / name]
    return next(f for f in files if f.is_file())


def verify(folder, report):
    computed = {f: sha(folder/f) for f in FILES}
    for f, key in FILES.items():
        if computed[f] != report[key]:
            raise RuntimeError(f'Checksum failed for {folder.name}/{f}')
    return computed


def previous(version, method):
    return json.loads(reference(version, f'decision/{method}/export.json').read_text())


def batch():
    g = np.load(ROOT/'cache/g_test.npy')
    item = np.load(ROOT/'cache/item_test.npy')
    starts = np.r_[0, 1 + np.flatnonzero(g[1:] != g[:-1])]
    sizes = np.diff(np.r_[starts, len(g)])
    np.testing.assert_array_equal(g[starts], np.arange(len(starts)))
    np.testing.assert_array_equal(item, np.arange(len(g)) - np.repeat(starts, sizes))
    return SimpleNamespace(starts=starts, sizes=sizes, d=SimpleNamespace(
        group=g, rows=np.arange(len(g)), item=item, name='test'))


def freeze(number, method, prior, sources, rule):
    return dict(number=number, method=method, parent=list(prior), rule=rule,
                parent_scores=previous(*prior)['score_vector_sha256'],
                source={file: sha(ROOT/file) for file in sorted(set(sources + ['v247/release.py']))})


def export(plan, fn, check=None):
    v, name = plan['number'], plan['method']
    before, method = plan['parent']
    recipe = reference(v, 'decision/choice.json')
    if json.loads(recipe.read_text()) != plan:
        raise RuntimeError('Source, parameters or parent differ from the frozen ranking')
    parent = ROOT/f'results_v{before}/decision/{method}'
    ref = previous(before, method)
    if sha(parent/'scores.npy') != ref['score_vector_sha256']:
        raise RuntimeError('Wrong base ranking')
    old = np.load(parent/'scores.npy')
    b = batch()
    new = fn(b, old.copy())
    assert new.shape == old.shape == b.d.group.shape and np.isfinite(new).all()
    if check is not None:
        check(b, old, new)
    out = ROOT/f'results_v{v}/decision'
    dest = out/name
    dest.mkdir(exist_ok=True, parents=True)
    ref_keys = pd.read_csv(ROOT/'data/test.csv.gz', usecols=KEYS,
                           keep_default_na=False, dtype=TYPES)[KEYS]
    pack = PackingReference(ref_keys)
    np.testing.assert_array_equal(pack.positions, b.d.item)
    np.testing.assert_array_equal(pack.groups, b.d.group)
    np.testing.assert_array_equal(pack.order, b.d.rows)
    assert pack.fingerprint == ref['test_fingerprint']
    a, z = pack.indices(old), pack.indices(new)
    delta = diff(pack, a, z)
    day = np.load(ROOT/'cache/day_test.npy')
    changed = np.logical_or.reduceat(a != z, pack.top_starts)
    delta.update(queries=len(changed), changed_scores=int((old != new).sum()),
                 by_day={str(d): dict(n=int((day[b.starts] == d).sum()),
                 changed=int((changed & (day[b.starts] == d)).sum())) for d in np.unique(day)})
    write(out/f'vs_v{before}.json', delta)
    del ref_keys, pack
    raw = export_files(ROOT/'data', dest, new, old, [name], sha(recipe), ref['packed_sha256'])
    report = {k.replace('v2_manifest_hash', 'choice_sha256').replace('v2', f'v{before}'): value
              for k, value in raw.items()}
    assert report[f'queries_with_changed_top10_order_vs_v{before}'] == delta['changed_top10_order']
    assert report[f'queries_with_changed_top1_vs_v{before}'] == delta['changed_top1']
    np.save(dest/'scores.npy', new)
    report.update(score_vector_sha256=sha(dest/'scores.npy'), parent=before, rule=plan['rule'],
                  parent_changes=delta)
    verify(dest, report)
    if (ROOT/f'v{v}/reference/decision/{name}/export.json').exists():
        verify(dest, previous(v, name))
    write(dest/'export.json', report)
    print(f'V{v}', report['packed_sha256'], delta, flush=True)
