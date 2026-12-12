"""Locate the effect on early dates, with no numerical search over strengths."""
import numpy as np
from v246.density import signals
from v246.directions import terms, order
from v233.base import ROOT, pd, dataset, current, observe, PreparedNDCG
OUT = ROOT/'results_v246/early'


def screen():
    rows = []
    for day in [0,1,2]:
        b, a, z = dataset(day)
        s = current(b, a, z)
        v = terms(b, a, signals(b, a))
        m = PreparedNDCG(b.d.group, b.d.item, b.d.y)
        ok = m.ideal > 0
        base = observe(b, m, ok, s)
        for name, shift in v.items():
            for first, last in [(1,3), (2,10), (4,10), (1,10), (9,12), (1,100)]:
                val = order(b, s, {name: (shift, first, last)})[name]
                d = observe(b, m, ok, val)-base
                rows.append(dict(name=name, first=first, last=last, day=day, n=len(d),
                                 delta=d[:,0].sum(), contact=d[:,1].sum(), opens=d[:,2].sum(),
                                 contacts=d[:,3].sum(), wins=int((d[:,0]>1.e-14).sum()),
                                 losses=int((d[:,0]< -1.e-14).sum())))
        print(day, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT/'local.csv', index=False)
    g = t.groupby(['name','first','last'])
    q = g.sum()
    q['delta'] = 1.e6*q.delta/q.n
    q['contact'] = 1.e6*q.contact/q.n
    q['positive'] = g.delta.agg(lambda x: (x>0).sum())
    print(q[['delta','contact','opens','contacts','wins','losses','positive']].round(1))


if __name__ == '__main__':
    screen()
