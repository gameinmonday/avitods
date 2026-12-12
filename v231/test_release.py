"""Portable consistency tests for the published aggregates and local TXT."""
import base64
import csv
import hashlib
import json
from pathlib import Path
import unittest
import zlib

ROOT = Path(__file__).resolve().parents[1]


def folder(n):
    archived = ROOT/f'v{n}/reference'
    return archived if archived.is_dir() else ROOT/f'results_v{n}'


def rows(name):
    with (folder(231)/name).open() as f:
        return list(csv.DictReader(f))


def content(n, name):
    return json.loads((folder(n)/name).read_text())


class TestPublishedResults(unittest.TestCase):
    def test_scoring(self):
        data = rows('positions.csv')
        fmt = {(r['day'], r['model'], int(r['k'])): r for r in data}
        self.assertEqual(len(fmt), 6 * 4 * 10)
        for day in ['0', '1', '2', '3', '4', 'all']:
            for model in ['V225', 'V209', 'V222', '99/1']:
                hist = [fmt[day, model, i] for i in range(1, 11)]
                for field in ['opens', 'contacts', 'with_action', 'with_contact']:
                    amounts = [int(r[field]) for r in hist]
                    self.assertEqual(amounts, sorted(amounts))
                for r in hist:
                    self.assertAlmostEqual(float(r['opens_contribution']) +
                                           float(r['contacts_contribution']),
                                           float(r['ndcg_through_k']), 13)
                total = sum(float(r['boundary_contribution']) for r in hist)
                self.assertAlmostEqual(total, float(hist[-1]['ndcg_through_k']), 13)
        for model in ['V225', 'V209', 'V222', '99/1']:
            five = [fmt[str(i), model, 10] for i in range(5)]
            n = sum(int(r['eligible']) for r in five)
            self.assertEqual(n, 31292)
            m = sum(int(r['eligible']) * float(r['ndcg_through_k']) for r in five) / n
            self.assertAlmostEqual(m, float(fmt['all', model, 10]['ndcg_through_k']), 13)
        for row in rows('contacts.csv'):
            day = row['period']
            if row['scenario'] != 'official' or day == 'late':
                continue
            for key, model in [('v225', 'V225'), ('reference', row['baseline'])]:
                self.assertAlmostEqual(float(row[key]), float(fmt[day, model, 10]['ndcg_through_k']), 13)

    def test_rebuild(self):
        production = content(225, 'decision/memory/export.json')
        fresh = content(226, 'checks/fresh.json')
        self.assertTrue(fresh['all_matched'])
        self.assertEqual(len(fresh['inputs']), 25)
        a = content(225, 'replay.json')
        b = content(226, 'checks/full.json')
        self.assertEqual(a['sha256'], b['sha256'])
        self.assertTrue(all(b['matches_frozen_release'].values()))
        self.assertEqual(production['packed_sha256'], b['sha256']['submission-top10.txt'])
        self.assertEqual(production['csv_sha256'], b['sha256']['submission.csv'])
        checks = content(231, 'checks.json')
        self.assertEqual(checks['test_99_vs_v225']['sha256'][1], production['packed_sha256'])
        for key in ['rows', 'queries']:
            self.assertEqual(production[key], checks['test'][key])
        self.assertEqual(production['top_indices'], checks['test_99_vs_v225']['positions'])


def check_txt(path):
    export = content(225, 'decision/memory/export.json')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != export['packed_sha256']:
        raise ValueError('File differs from the frozen V225 submission')
    header, fingerprint, packed = data.decode('ascii').splitlines()
    if header != 'BOOTCAMP-TOP10-1' or fingerprint != export['test_fingerprint']:
        raise ValueError('Unexpected header or test data')
    count = len(zlib.decompress(base64.b64decode(packed, validate=True)))
    if count != export['top_indices']:
        raise ValueError('Invalid number of ranked entries')
    print(f'V225 OK, {len(data)} bytes, {count} ranked entries')


if __name__ == '__main__':
    import sys
    if len(sys.argv) == 2 and not sys.argv[1].startswith('-'):
        check_txt(Path(sys.argv[1]))
    else:
        unittest.main()
