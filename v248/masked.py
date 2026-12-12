"""Exact V225 masking experiment for subsequent price decisions."""
from v248.stack import OUT, NAMES, combine, pctr, shifts, devices, read, changes, np, pd
from v233.masked import CUTS, evaluate
import sys


def factory(b, a, key, ix, small):
    rows = read('gap' if key == 'gap' else key[1])[ix]
    masks = {}
    for cut in CUTS:
        v = a[ix,:11].copy()
        v[(v[:,8] > 0) & (v[:,10] < cut),8] = 0
        masks[cut] = changes(v, rows)['demand']
    sku = {name: val[ix] for name, val in shifts(b, a, devices(b)).items()}
    buckets = pctr(b, a)[ix]
    return lambda base, h: combine(small, base, masks[h], sku, buckets)


if __name__ == '__main__':
    evaluate(OUT, NAMES, factory, sys.argv[1:] or ['gap','d3','d4'])
    for tag in ['gap', 'late', 'd3', 'd4']:
        f = pd.read_csv(OUT.parent/f'checks/{tag}_masks.csv')
        g = pd.read_csv(OUT.parents[1]/f'results_v240/checks/{tag}_masks.csv')
        for col in ['delta', 'contact_delta', 'open_delta', 'weighted']:
            f[col] -= f.rep.map(g[g.model == 'demand'].set_index('rep')[col])
        f.groupby('model')[['delta','weighted','contact_delta','open_delta']].agg(['min','max','mean']).to_csv(
            OUT.parent/f'checks/{tag}_vs_v240.csv')
