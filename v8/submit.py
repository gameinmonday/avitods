"""Apply a frozen V8 recipe to the original V3 test components and optionally pack it."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from v8.data import load_split
from v8.tune import BASELINE, predict


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save_scores(path, scores):
    """Keep a verified, identical vector in place when a submission is repeated."""
    if path.is_file():
        previous = np.load(path, mmap_mode='r', allow_pickle=False)
        if previous.dtype == scores.dtype and np.array_equal(previous, scores):
            return
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        tmp = Path(temp) / 'scores.npy'
        np.save(tmp, scores, allow_pickle=False)
        tmp.replace(path)


def previous_export(out, score_sha, inputs):
    receipt = out / 'export.json'
    if not receipt.is_file():
        return None
    report = json.loads(receipt.read_text())
    if report.get('input_scores_sha256') != score_sha or report.get('input_files_sha256') != inputs:
        return None
    for name, field in [('submission.csv', 'csv_sha256'), ('submission.csv.gz', 'csv_gz_sha256'),
                        ('submission-top10.txt', 'packed_sha256')]:
        path = out / name
        if not path.is_file() or digest(path) != report.get(field):
            return None
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', type=Path, help='Frozen choice.json or its recipe object')
    parser.add_argument('--out', type=Path, default=ROOT / 'results_v8/submission')
    parser.add_argument('--check-baseline', action='store_true', help='Verify exact V2/V3 score reconstruction on test and exit without writing files')
    parser.add_argument('--scores-only', action='store_true', help='Write only scores.npy in original test order')
    args = parser.parse_args()

    split = load_split('test', labels=False)
    if args.check_baseline:
        base, incumbent = split.reconstruct()
        np.testing.assert_array_equal(base, split.baseline)
        np.testing.assert_array_equal(incumbent, split.incumbent)
        np.testing.assert_array_equal(predict(split, BASELINE), split.incumbent)
        print(json.dumps({'test_rows': len(incumbent), 'v2_scores_exact': True, 'v3_scores_exact': True}))
        return

    frozen = ROOT / 'v8/reference/choice.json'
    recipe_file = args.recipe or (frozen if frozen.is_file() else ROOT / 'results_v8/choice.json')
    choice = json.loads(recipe_file.read_text())
    if choice.get('frozen') is False:
        raise ValueError(f'Unfrozen recipe in {recipe_file}')
    recipe = choice.get('recipe', choice)
    scores = np.asarray(predict(split, recipe), dtype=np.float64)
    if scores.shape != (len(split.rows),) or not np.isfinite(scores).all():
        raise ValueError('The recipe must produce one finite score per test pair')
    protected = {ROOT / n for n in ('data', 'results', 'results_v2', 'results_v3', 'results_v6', 'results_v7')}
    out = args.out.resolve()
    if out in protected:
        parser.error('Choose a separate V8 output directory')
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'scores.npy'
    save_scores(path, scores)
    score_sha = digest(path)
    result = {'rows': len(scores), 'recipe': recipe, 'scores': str(path), 'scores_sha256': score_sha}
    if not args.scores_only:
        from v8.pack_candidate import pack_candidate
        from v2.ensemble import write_json
        inputs = {name: digest(ROOT / name) for name in
                  ('data/test.csv.gz', 'data/sample_submission.csv', 'results_v3/submission-top10.txt')}
        report = previous_export(out, score_sha, inputs)
        if report is None:
            report = pack_candidate(path, out)
        provenance = {'input_files_sha256': inputs, 'frozen_recipe': recipe,
                      'recipe_file_sha256': digest(recipe_file)}
        if any(report.get(k) != value for k, value in provenance.items()):
            report.update(provenance)
            write_json(out / 'export.json', report)
        result.update(packed=str(out / 'submission-top10.txt'), packed_sha256=report['packed_sha256'])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
