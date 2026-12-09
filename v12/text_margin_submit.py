"""Score test candidates with the frozen V12 text-margin recipe and pack the Stepik file."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'v3')]
from data.pack_submission import pack_submission
from v2.ensemble import write_json
from v3.release import KEYS, TYPES, PackingReference, sha
from v8.pack_candidate import changed_sets, pack_candidate
from v9.pctr_gate import make_predictors, references
from v9.text_features import prepare
from v12.text_margin import SPEC, predict

BASELINE_HASH = 'c03684a4ae90b6f76c7d7a56952111160c80d0d48d613e6b017711d115838ec0'
FEATURE_HASH = 'cd2ef61d3998c948f6c05bed620c28329f464097335a72832fadf1ea08b153b8'


def verify_baseline(keys, reference, path, scores):
    if path.is_file():
        if sha(path) != BASELINE_HASH:
            raise ValueError('The supplied TXT differs from the published 99/1 answer')
        return reference.verify(path, scores)
    # Fresh installations may only have raw test keys and the component score arrays.
    raw = pack_submission(keys.assign(score=scores)).encode('ascii')
    if hashlib.sha256(raw).hexdigest() != BASELINE_HASH:
        raise ValueError('The reconstructed 99/1 TXT differs from the published SHA-256')
    return reference.indices(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'results_v12/text_margin/submission')
    parser.add_argument('--rebuild-phrase', action='store_true', help='Recompute the cached V9 phrase scores from raw query and title')
    parser.add_argument('--baseline-txt', type=Path, default=ROOT/'results_v7/fixed01/submission-top10.txt')
    args = parser.parse_args()
    started = time.monotonic()
    out = args.out.resolve()
    if out in {(ROOT/'results_v3').resolve(), args.baseline_txt.resolve().parent}:
        parser.error('Choose a separate output directory for V12')
    frozen = ROOT/'results_v12/text_margin/choice.json'
    if frozen.is_file() and json.loads(frozen.read_text()) != SPEC:
        raise ValueError('Text-margin specification differs from its evaluated recipe')
    features_path = ROOT/'results_v9/text/phrase_test.npy'
    if args.rebuild_phrase or not features_path.is_file():
        prepare('test')
    if sha(features_path) != FEATURE_HASH:
        raise ValueError('Cached text feature differs from the frozen contest version; use --rebuild-phrase')
    phrase = np.load(features_path, mmap_mode='r', allow_pickle=False)
    group, item, _, v3, tiny, pctr, _ = references('test')
    anchor = make_predictors(group, v3, tiny, pctr)[0]
    if phrase.shape != anchor.shape or not np.isfinite(phrase).all():
        raise ValueError('Expected one finite text feature in original test order')
    candidate = predict(group, item, anchor, phrase)
    out.mkdir(parents=True, exist_ok=True)
    path = out/'scores.npy'
    with tempfile.TemporaryDirectory(dir=out) as temporary:
        tmp = Path(temporary)/'scores.npy'
        np.save(tmp, candidate, allow_pickle=False)
        tmp.replace(path)
    keys = pd.read_csv(ROOT/'data/test.csv.gz', usecols=KEYS, dtype=TYPES, keep_default_na=False)[KEYS]
    ref = PackingReference(keys)
    before = verify_baseline(keys, ref, args.baseline_txt, anchor)
    release = pack_candidate(path, out)
    after = ref.verify(out/'submission-top10.txt', candidate)
    diff = before != after
    release.update(candidate='v12_text_margin', frozen_recipe=SPEC, phrase_sha256=FEATURE_HASH)
    write_json(out/'export.json', release)
    comparison = {'baseline': '99% V3 + 1% tiny', 'baseline_packed_sha256': BASELINE_HASH,
                  'candidate_packed_sha256': release['packed_sha256'], 'rows': len(group),
                  'queries': len(ref.top_starts), 'positions': len(after),
                  'changed_top1': int(np.count_nonzero(diff[ref.top_starts])),
                  'changed_top10_order': int(np.count_nonzero(np.logical_or.reduceat(diff, ref.top_starts))),
                  'changed_top10_set': int(changed_sets(before, after, ref.top_starts)),
                  'changed_positions': int(np.count_nonzero(diff)),
                  'elapsed_seconds': round(time.monotonic()-started, 3)}
    write_json(out/'comparison_99_1.json', comparison)
    print(json.dumps(comparison, indent=2))


if __name__ == '__main__':
    main()
