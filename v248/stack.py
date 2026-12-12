"""Do the historical and in-slate price rules complement each other?"""
from v233.base import (current, paired, cold, ROOT, trial, write, digest, np, pd,
                       verify, ordered, PreparedNDCG, middle)
from v235.encode import read as devices
from v235.rules import shifts
from v240.build import read
from v240.rules import order, changes
from v247.paired import changes as versus
from v246.density import signals
from v246.directions import terms

OUT = ROOT / 'results_v248/stack'
NAMES = ['local', 'before', 'together', 'merge', 'penalty', 'conflict', 'inner', 'minority']
ANCHOR = ROOT / 'results_v240/order'
SKU = ROOT / 'results_v235/roles'
SPEC = dict(primary='local', anchor='V225 memory and V240 demand',
    source={p: digest(ROOT/p) for p in ['v233/base.py', 'v235/peers.py', 'v235/rules.py', 'v240/rules.py',
                                        'v246/density.py', 'v246/directions.py', 'v247/paired.py']},
    rule='Apply the original V240 demand correction on positions 2 to 10, retaining the score scale. '
         'Then add the V235 local adjustment once. Controls invert the order, limit both signals to '
         'V240 positions, use alternative price measures, prevent double counting, restrict to places '
         '4-10, or promote the low pCTR minority in otherwise high-pCTR slates. No new parameter tuning.',
    selection='V235 local and V240 demand improved all five dates over V225 separately. Slight negative '
              'direct contact contribution in each. D3, D4 and gap are previously used.',
    gate='Assess V225, V240 and V235 on all dates, both weighted late and overall, D3 parts, full gap, '
         'stress, direct contact gains. Check influence of individual searches.')


def archived(b, s, adjustments):
    return ordered(b, s, order(b, s, {'demand': adjustments})['demand'])


def combine(b, s, demand, sku, regime):
    base = archived(b, s, demand)
    local = sku['local']
    return dict(local=base+local, before=archived(b, s+local, demand),
                together=archived(b, s, demand+local), merge=base+sku['merge'],
                penalty=base+sku['penalty'], conflict=base+local*(demand == 0),
                inner=middle(b, base, local), minority=base+local+regime)


def pctr(b, a):
    g = signals(b, a)
    return .35*(a[:, 0] > 0)*((a[:, 0].astype(float) < .16) & (g['high_group_centered'] < -.5))


def predict(b, a, s, gap=False):
    key = 'gap' if gap else str(b.d.name)
    demand = changes(a, read(key))['demand']
    sku = shifts(b, a, devices(b))
    if not gap:
        verify(b, archived(b, s, demand), ANCHOR, 'demand')
        verify(b, s+sku['local'], SKU, 'local')
    return combine(b, s, demand, sku, pctr(b, a))


if __name__ == '__main__':
    trial('v248/stack.py', SPEC, OUT, lambda b, a, z: predict(b, a, current(b, a, z)), NAMES)
    paired(OUT, NAMES)
    cold(OUT, lambda b, a, s: predict(b, a, s, True))
    versus(OUT, NAMES, ANCHOR, 'demand', 'v240')
    versus(OUT, NAMES, SKU, 'local', 'v235')
