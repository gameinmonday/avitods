"""Look for historical signals that explain ranking errors using only the early dates."""
from v249.shared import ROOT, np, read, NAMES, dataset
from v246.screen import score, summary
from v233.base import current

OUT = ROOT / 'results_v249/screen'


def signals(matrix):
    raw = dict(zip(NAMES, matrix.T))
    weight = raw['confidence']
    changed = raw['effective']
    return {**raw, 'weighted':changed*weight, 'prior_weighted':raw['prior']*weight,
         'fresh_weighted':raw['fresh']*weight, 'residual':raw['change']*weight,
         'stable_prior': raw['prior']*(raw['same_query']>.5), 'another': raw['prior']*(raw['same_query']<.5),
         'adjusted_price': raw['peer_price']*weight, 'weighted_promo':raw['promotion']*weight}


if __name__ == '__main__':
    rows = []
    for day in (0,1,2):
        b,a,z = dataset(day)
        s = current(b,a,z)
        rows.extend(score(b,s,signals(read(str(day))),day))
    g = summary(rows, OUT)
    print(g.loc[g.z.abs().nlargest(12).index,['z','beta','agreement','level']].round(4))
