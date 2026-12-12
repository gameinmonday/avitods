"""Combine the V240 history rule with V235 penalties for expensive counterparts."""
import hashlib
from v235.predict import test
from v247.release import ROOT, np, freeze, previous, write, reference, json

KEY = 'penalty'
PRIOR = (240, 'demand')
OUT = ROOT / 'results_v248/decision'


def choice():
    sources = ['v223/measures.py','v235/parse.py','v235/predict.py','v248/decision.py','v248/export.py']
    return freeze(248, KEY, PRIOR, sources,
        'Use V240 positions. If there is a lower price for a comparable variant of an electronic '
        'device with the same model and memory role, subtract .10. Exempt offers already promoted '
        'by V225, conflicts in the query, and offers with a countervailing capacity advantage. '
        'Re-sort all positions including the top-ten boundary.')


def predict(b, old):
    x = np.load(ROOT/'cache/X_test.npy', mmap_mode='r')
    value = test(b,x)['penalty']
    assert np.isin(value,[0.,-.10]).all()
    receipt = json.loads(reference(235,'audit/test.json').read_text())
    assert hashlib.sha256(value.astype('<f8').tobytes()).hexdigest() == receipt['f8_sha256']['penalty']
    return old + value


if __name__ == '__main__':
    write(OUT/'choice.json', choice())
