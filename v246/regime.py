"""Small pCTR minority inside a high-pCTR slate. Early evidence is sparse."""
from v246.density import signals
from v246.directions import terms, order
from v233.base import ROOT, trial, current, cold, paired, digest, np

OUT = ROOT / 'results_v246/regime'
NAMES = ['low', 'inside', 'cut', 'mixed', 'minority', 'front']
SPEC = dict(primary='low', anchor='V225 memory',
            source={p: digest(ROOT/p) for p in ['v246/density.py', 'v246/screen.py', 'v246/directions.py',
                                                 'v246/local.py', 'results_v246/early/all.csv', 'results_v246/early/local.csv']},
            motivation='Most slates lie in one of two pCTR modes. The less common item type had more '
                       'actions than expected by a V225 conditional softmax on D0–2. A smaller pCTR '
                       'than .16 in a slate with over 75 percent of its items at or above .16 showed '
                       'a positive residual. Evidence very sparse. The full low adjustment in D0-2 '
                       'improved ten queries and harmed ten. Using local gap alone had negative NDCG.',
            rule='Add .35 for positive pCTR below .16 in a high slate. Controls fix membership, '
                 'limit to 9–12, allow all high-majority slates, take the smaller group at a large '
                 'gap or just measure the size of the next gap.',
            gate='Repeated dates. Positive early, D3, three D3 parts, D4, weighted and unweighted '
                 'late and all, direct contact contribution and gap. Inspect sample size.')


def decisions(b, a, s):
    g = signals(b, a)
    t = terms(b, a, g)
    return dict(low=s+t['low'], **order(b, s, dict(inside=(t['low'], 1, 10), cut=(t['low'], 9, 12))),
                mixed=s+.35*(a[:, 0] > 0)*((a[:, 0].astype(float) < .16) & (g['high_group_centered'] < -.5)),
                minority=s+t['minority'], front=s+t['front'])


if __name__ == '__main__':
    trial('v246/regime.py', SPEC, OUT, lambda b, a, z: decisions(b, a, current(b, a, z)), NAMES)
    paired(OUT, NAMES)
    cold(OUT, decisions)
