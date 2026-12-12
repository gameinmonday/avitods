"""Audit NDCG using original IDs, then decompose it by action and cutoff."""
import base64
import hashlib
import json
import zlib
import numpy as np
import pandas as pd
from v186.context import dataset
from v218.panel import blend, read
from v225.combine import (ROOT, current, ordered, apply, terms, evidence, raw, Blocks,
                          SEEDS, vote, effects)

OUT = ROOT / 'results_v273/impact'
WEIGHTS = 1. / np.log2(2. + np.arange(10))
SLOPE = WEIGHTS - np.r_[WEIGHTS[1:], 0.]


from v231.audit import verify_rows
from v250.base import score as baseline248
from v248.stack import archived, changes, read as history


from v267.team import run_once,net,teaching,forecasts,protect


def audit_day(d, day, reference, rows):
    b, a, z = dataset(day)
    v209 = current(b, a, z)
    v219 = ordered(b, v209, apply(b, v209, terms(b, a, False))['joint'])
    x = np.stack([raw(d, seed, day, min(day, 3)) for seed in SEEDS]).astype(float)
    v222 = vote(b, v219, evidence(b, x), 6)
    v225 = v222 + effects(b, a)['memory']
    v240 = archived(b, v225, changes(a, history(str(day)))['demand'])
    v248 = baseline248(b)
    _,candidates,*_=run_once(b,a,v248)
    v258=candidates['review']
    h=min(day,3)
    v263=protect(b,v258,vote(b,v258,net(b,d,day,h),2),forecasts(b),1)
    v267=vote(b,v258,teaching(b,d,day,h),2)
    grp, item, y = b.d.group, b.d.item, b.d.y.astype(float)
    ix = b.starts[:, None] + np.arange(10)
    mask = ix < (b.starts + b.sizes)[:, None]
    ix[~mask] = 0

    def labels(score):
        assert np.isfinite(score).all()
        order = np.lexsort((item, -score, grp))
        return y[order[ix]] * mask

    idcg = labels(y) @ WEIGHTS
    valid = idcg > 0
    ideal = idcg[valid]
    qid = grp[b.starts][valid]
    assert len(ideal) == (reference.day == day).sum()
    ref = reference.loc[qid]
    for name, score, field in [('99/1', blend(b.d), 'blend99'), ('V209', v209, 'joint'),
                               ('V222', v222, 'six'), ('V225', v225, 'memory'),
                               ('V240', v240, 'demand'), ('V248', v248, 'penalty'),
                               ('V258', v258, 'review'), ('V263', v263, 'allow'), ('V267', v267, 'open')]:
        top = labels(score)[valid]
        metric = (top @ WEIGHTS) / ideal
        np.testing.assert_allclose(metric, ref[field].to_numpy(), rtol=0, atol=2.e-15)
        cumulative = np.cumsum(top, axis=1)
        cuts = cumulative * SLOPE / ideal[:, None]
        np.testing.assert_allclose(cuts.sum(axis=1), metric, rtol=0, atol=2.e-15)
        opens = top == 1
        contacts = top == 3
        for k in range(1, 11):
            sel = np.s_[:, :k]
            rows.append(dict(day=day, model=name, k=k, eligible=len(qid),
                             opens=int(opens[sel].sum()), contacts=int(contacts[sel].sum()),
                             with_action=int((top[sel].sum(axis=1) > 0).sum()),
                             with_contact=int(contacts[sel].any(axis=1).sum()),
                             opens_sum=float(((opens[sel] @ WEIGHTS[:k]) / ideal).sum()),
                             contacts_sum=float(((contacts[sel] @ WEIGHTS[:k]) * 3 / ideal).sum()),
                             boundary_sum=float(cuts[:, k-1].sum())))
    print('Passed day', day, 'eligible', len(qid), flush=True)


def compare_files():
    g = read('test', 'g')
    starts = np.r_[0, 1 + np.flatnonzero(g[1:] != g[:-1])]
    sizes = np.diff(np.r_[starts, len(g)])
    width = np.minimum(sizes, 10)
    first = np.cumsum(width) - width
    paths = ['results_v7/fixed01', 'results_v267/decision/open']
    codes, hashes, fingerprints = [], [], []
    for p in paths:
        data = (ROOT / p / 'submission-top10.txt').read_bytes()
        hashes.append(hashlib.sha256(data).hexdigest())
        header, fid, body = data.decode().splitlines()
        assert header == 'BOOTCAMP-TOP10-1'
        fingerprints.append(fid)
        codes.append(np.frombuffer(zlib.decompress(base64.b64decode(body, validate=True)), 'u1'))
        assert len(codes[-1]) == width.sum()
        assert (codes[-1] < np.repeat(sizes, width)).all()
        assert len(np.unique(codes[-1] + np.repeat(starts, width))) == width.sum()
    assert len(set(fingerprints)) == 1
    assert hashes[0] == 'c03684a4ae90b6f76c7d7a56952111160c80d0d48d613e6b017711d115838ec0'
    assert hashes[1] == '4ee45078019e086408186ebb433eab3a9802dcea650efd168a26bb2e6d670e7d'
    changed = codes[0] != codes[1]
    def group_sorted(v):
        return np.sort(v.astype(int) + np.repeat(starts, width))
    different = group_sorted(codes[0]) != group_sorted(codes[1])
    return dict(sha256=hashes, positions=len(changed), changed_positions=int(changed.sum()),
                changed_winners=int(changed[first].sum()),
                changed_order_or_set=int(np.maximum.reduceat(changed, first).sum()),
                changed_set=int(np.maximum.reduceat(different, first).sum()))


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    checks = {p: verify_rows(p) for p in ('test', 'train')}
    checks['test_99_vs_v267'] = compare_files()
    print(checks, flush=True)
    def frame(folder):
        return pd.read_csv(ROOT / folder / 'per_query.csv.gz',
                           float_precision='round_trip').set_index('query_index')
    reference = frame('results_v225/stack')
    reference['demand'] = frame('results_v240/order').demand
    reference['penalty'] = frame('results_v248/stack').penalty
    reference['review'] = frame('results_v258/entry').review
    reference['allow'] = frame('results_v263/stack').allow
    reference['open'] = frame('results_v267/team').open
    reference['joint'] = frame('results_v209/combined').joint
    reference['six'] = frame('results_v222/vote').six
    assert len(reference) == 31292
    d = Blocks('train')
    rows = []
    for day in range(5):
        audit_day(d, day, reference, rows)
    f = pd.DataFrame(rows)
    agg = f.drop(columns='day').groupby(['model', 'k'], as_index=False).sum()
    agg['day'] = 'all'
    t = pd.concat([f, agg], ignore_index=True)
    for k in ['opens', 'contacts', 'boundary']:
        t[k + '_contribution'] = t.pop(k + '_sum') / t.eligible
    t['ndcg_through_k'] = t.opens_contribution + t.contacts_contribution
    t['action_rate'] = t.with_action / t.eligible
    t['contact_rate'] = t.with_contact / t.eligible
    t.to_csv(OUT/'positions.csv', index=False)
    calc = t.set_index(['day', 'model', 'k']).drop(columns='eligible')
    diffs = pd.concat({v: calc.xs('V267', level=1) - calc.xs(v, level=1)
                       for v in ['99/1', 'V209', 'V222', 'V225', 'V240', 'V248', 'V258', 'V263']}, names=['baseline'])
    diffs.to_csv(OUT/'differences.csv')
    checks.update(queries_compared=len(reference), models=9, max_abs_error_bound=2.e-15)
    (OUT/'checks.json').write_text(json.dumps(checks, indent=2) + '\n')
    print(diffs.loc['99/1', 'all'].to_string())


if __name__ == '__main__':
    run()
