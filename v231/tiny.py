"""Measure how much retraining V6 changes the two original rankings, without labels."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from evaluate import blend_scores, group_starts

ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(work, output):
    group = np.load(work/'cache/g_test.npy')
    tie = np.load(work/'cache/item_test.npy')
    starts = group_starts(group)
    idx = np.arange(len(group))
    sizes = np.diff(np.r_[starts, len(group)])
    offset = idx - np.repeat(starts, sizes)
    np.testing.assert_array_equal(tie, offset)
    paths = [work/'v3/final_test.npy', work/'v6/tiny/pred_test.npy', output/'pred_test.npy']
    hashes = [file_hash(p) for p in paths]
    assert hashes[:2] == ['3c21abb4ad973c2e0236d8d0a2682f2e6f0699593b599037d728eb07fed970e2',
                          'cc16ce18c95b882e4b4ff0f669b83b10ce658578f245927ef8b8b6763b6c70f2']
    main, tiny, retrained = [np.load(p) for p in paths]
    assert all(v.shape == group.shape and np.isfinite(v).all() for v in [main, tiny, retrained])

    def changes(weight):
        def order(v):
            scores = blend_scores(group, main, v, weight)
            return np.lexsort((tie, -scores, group))
        a, b = order(tiny), order(retrained)
        diff = (offset < 10) & (a != b)
        member = np.zeros(len(group), dtype=int)
        member[a[offset < 10]] += 1
        member[b[offset < 10]] -= 1
        total = np.add.reduceat(diff.astype(int), starts)
        return dict(changed_winners=int(diff[starts].sum()), changed_positions=int(diff.sum()),
                    changed_order_or_set=int((total > 0).sum()),
                    changed_set=int(np.logical_or.reduceat(member != 0, starts).sum()))

    comparison = dict(rows=len(group), queries=len(starts), positions=int((offset < 10).sum()),
                      input_order=['V3', 'V6 frozen', 'V6 retrained'], sha256=hashes,
                      only_tiny=changes(1.), blend99=changes(.01))
    folder = ROOT/'results_v231'
    folder.mkdir(exist_ok=True, parents=True)
    (folder/'tiny.json').write_text(json.dumps(comparison, indent=2) + '\n')
    print(comparison)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path, help='Full V225 work directory holding V3, cached indices and V6.')
    parser.add_argument('--retrained', type=Path, help='V6 output, default is WORK/v6/retrained.')
    args = parser.parse_args()
    run(args.work, args.retrained or args.work/'v6/retrained')
