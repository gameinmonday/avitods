"""Portable action breakdown. Only day-level aggregates are embedded."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results_v273/impact'


def build():
    source = OUT / 'positions.csv'
    if not source.exists():
        source = ROOT / 'v273/reference/impact/positions.csv'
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
    assert len(rows) == 540
    template = (ROOT / 'v231/explore.html').read_text()
    template = template.replace('V225','V267').replace('<option>V222</option>',
                '<option>V222</option><option>V225</option><option>V240</option><option>V248</option>'
                '<option>V258</option><option>V263</option><option>V267</option>')
    template=template.replace('С чем сравнить V267<select','С чем сравнить<select').replace(
        '<div class="controls">','<div class="controls"><label>Решение<select id="candidate">'
        '<option>V267</option><option>V263</option><option>V258</option><option>V248</option>'
        '<option>V240</option><option>V225</option></select></label>')
    template=template.replace('const a=data[ref],b=data.V267;', "const label=$('candidate').value,a=data[ref],b=data[label];")
    template=template.replace("справа V267.';", "справа '+label+'.';").replace(
        "$('reference').onchange=draw;", "$('candidate').onchange=draw;$('reference').onchange=draw;")
    template=template.replace('Проверка V267','Сравнение версий').replace('Какие объявления V267 подняла в десятку','Открытия и контакты в первой десятке')
    template=template.replace('grid-template-columns:1fr 1fr;gap:14px','grid-template-columns:repeat(3,minmax(0,1fr));gap:14px')
    raw = json.dumps(data, separators=(',', ':')).replace('<', r'\u003c')
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / 'impact.html').write_text(template.replace('/*DATA*/', raw))


if __name__ == '__main__':
    build()
