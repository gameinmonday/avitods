"""Standalone verification of each packed entry and all CSV fields. No training imports."""
import argparse
import base64
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import zlib

ROOT = Path(__file__).resolve().parents[1]
FIELDS = {'scores.npy':'score_vector_sha256', 'submission.csv':'csv_sha256',
          'submission.csv.gz':'csv_gz_sha256', 'submission-top10.txt':'packed_sha256'}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def locate(v, rel):
    uri = ROOT/f'v{v}/reference/decision'/rel
    if not uri.exists():
        uri = ROOT/f'results_v{v}/decision'/rel
    return uri


def decode(path, export):
    raw = path.read_bytes()
    if len(raw) != export['packed_bytes'] or hashlib.sha256(raw).hexdigest() != export['packed_sha256']:
        raise ValueError('This is not the selected version of submission-top10.txt')
    head, test, payload, last = raw.split(b'\n')
    assert not last and head == b'BOOTCAMP-TOP10-1' and test.decode() == export['test_fingerprint']
    stream = zlib.decompressobj()
    records = stream.decompress(base64.b64decode(payload, validate=True)) + stream.flush()
    assert stream.eof and not stream.unused_data and not stream.unconsumed_tail
    assert len(records) == export['top_indices']
    return records


def verify(version, work, data, txt):
    recipe = locate(version, 'choice.json')
    design = json.loads(recipe.read_text())
    key = design['method']
    record = json.loads(locate(version, f'{key}/export.json').read_text())
    if txt is not None:
        packed = decode(txt, record)
        print(f'V{version} OK, {txt.stat().st_size} bytes, {len(packed)} positions')
        return
    import numpy as np
    path = work/f'results_v{version}/decision'/key
    dest = path.parent.parent/'audit'
    dest.mkdir(exist_ok=True, parents=True)
    assert record['choice_sha256'] == sha(recipe)
    for name, h in design['source'].items():
        assert sha(ROOT/name) == h, name
    hashes = {k: sha(path/k) for k in FIELDS}
    assert all(record[FIELDS[k]] == h for k,h in hashes.items())
    parent, tag = design['parent']
    old = work/f'results_v{parent}/decision'/tag/'scores.npy'
    assert sha(old) == design['parent_scores']
    prior, scores = np.load(old), np.load(path/'scores.npy')
    assert prior.shape == scores.shape and np.isfinite(scores).all()
    packed = decode(path/'submission-top10.txt', record)
    with gzip.open(path/'submission.csv.gz','rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == hashes['submission.csv']
    seen = set()
    fingerprints = hashlib.sha256()
    start = end = pos = leader = changed = members = entries = 0

    def close():
        nonlocal start, pos, leader, changed, members, entries
        n = end-start
        assert 0 < n <= 256
        now = sorted(range(n), key=lambda j: (-scores[j+start], j))[:10]
        before = sorted(range(n), key=lambda j: (-prior[j+start], j))[:10]
        assert list(packed[pos:pos+len(now)]) == now
        leader += int(before[0] != now[0])
        changed += int(before != now)
        members += int(set(now) != set(before))
        entries += sum(i != j for i,j in zip(now, before, strict=True))
        pos += len(now)
        start = end

    with gzip.open(data/'test.csv.gz', 'rt', newline='', encoding='utf-8-sig') as source, \
         (data/'sample_submission.csv').open(newline='', encoding='utf-8-sig') as table, \
         (path/'submission.csv').open(newline='', encoding='utf-8-sig') as result:
        full, wanted, submitted = map(csv.reader, (source, table, result))
        assert next(full)[:2] == ['search_id','item_id']
        assert next(wanted) == next(submitted) == ['search_id','item_id','score']
        prev = None
        for a,b,c in zip(full, wanted, submitted, strict=True):
            assert len(c) == 3 and a[:2] == b[:2] == c[:2]
            group, item, raw = c
            assert math.isfinite(float(raw)) and float(raw) == scores[end]
            if prev != group:
                if prev is not None:
                    close()
                assert group not in seen
                seen.add(group)
                prev = group
                last = ''
            assert item > last
            last = item
            fingerprints.update(f'{len(group)}:{group}{len(item)}:{item}'.encode('utf-8'))
            end += 1
        close()
    assert fingerprints.hexdigest() == record['test_fingerprint']
    assert end == len(scores) == record['rows'] == 979632
    assert pos == len(packed) == 287393 and len(seen) == record['queries'] == 29368
    effects = dict(changed_top1=leader, changed_top10_order=changed,
                   changed_top10_set=members, changed_positions=entries)
    assert all(v == record['parent_changes'][k] for k,v in effects.items())
    info = dict(version=version, sha256=hashes, rows=end, queries=len(seen), packed_positions=pos,
                parent=parent, effects=effects, source=sha(Path(__file__)))
    (dest/'files.json').write_text(json.dumps(info, indent=2)+'\n')
    print(version, end, len(seen), pos, effects, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('version', type=int)
    parser.add_argument('--txt', type=Path)
    parser.add_argument('--work-dir', type=Path, default=ROOT)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    args = parser.parse_args()
    verify(args.version, args.work_dir, args.data_dir, args.txt)
