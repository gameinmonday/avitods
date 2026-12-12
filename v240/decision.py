"""Frozen V240, positions 2–10 by historical peers with a high relative pCTR."""
from v247.release import ROOT, freeze, write, reference, json, np

KEY = 'demand'
PRIOR = (225, 'memory')
OUT = ROOT / 'results_v240/decision'


def choice():
    sources = ['v190/tokens.py', 'v240/peers.cpp', 'v240/build.py', 'v240/rules.py',
               'v240/predict.py', 'v180/context.py', 'v240/decision.py', 'v240/export.py']
    return freeze(240, KEY, PRIOR, sources,
        'Reorder positions 2 through 10 of V225 only. Unseen listings need price >0, at least five '
        'other archived peers and a contextual pCTR percentile >=.75. Adjust by +.10 in the lowest '
        'price quartile and -.10 in the highest. Keep scores per position.')


def check(b, old, new):
    first = np.lexsort((b.d.item, -old, b.d.group))
    last = np.lexsort((b.d.item, -new, b.d.group))
    rank = np.arange(len(old)) - np.repeat(b.starts, b.sizes)
    fixed = (rank == 0) | (rank >= 10)
    np.testing.assert_array_equal(first[fixed], last[fixed])
    np.testing.assert_array_equal(old[first], new[last])


if __name__ == '__main__':
    write(OUT/'choice.json', choice())
