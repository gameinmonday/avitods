"""Portable action breakdown. Only day-level aggregates are embedded."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results_v257/impact'


def build():
    source = OUT / 'positions.csv'
    if not source.exists():
        source = ROOT / 'v257/reference/impact/positions.csv'
    with source.open() as f:
        rows = list(csv.DictReader(f))
    data = {}
    keep = ('eligible', 'opens', 'contacts', 'with_action', 'with_contact',
            'opens_contribution', 'contacts_contribution', 'boundary_contribution')
    for row in rows:
        day = row['day']
        name = row['model']
        block = data.setdefault(day, {}).setdefault(name, [])
        assert int(row['k']) == 1 + len(block)
        block.append({k: float(row[k]) for k in keep})
    assert len(rows) == 360
    template = (ROOT / 'v231/explore.html').read_text()
    template = template.replace('V225','V248').replace('<option>V222</option>',
                '<option>V222</option><option>V225</option><option>V240</option>')
    raw = json.dumps(data, separators=(',', ':')).replace('<', r'\u003c')
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / 'impact.html').write_text(template.replace('/*DATA*/', raw))


if __name__ == '__main__':
    build()
