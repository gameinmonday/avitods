"""Evaluate the direction of timing residuals on days 0–2."""
from v194.common import analyze,np
from v194.interval import OUT,timing
def study(r,b,a):
    d=timing(b,a)
    seen=d['viewed']
    for kind in ['later','offer','own','earlier']:
        dt=d[kind]
        r.bins(kind,dt,seen,[5,15,30,60,180,600,3600,86400])
        for k,v in [('all',seen),('single',seen&(a[:,8]==1)),('multiple',seen&(a[:,8]>1))]:
            r.add(f'{k}_{kind}_quick',v&(dt<=10))
            r.add(f'{k}_{kind}_phase',v&(dt>10)&(dt<=60))
            r.add(f'{k}_{kind}_recent',v&(dt<=120))
            r.add(f'{k}_{kind}_short',v&(dt<=600))
    r.add('last',seen&(d['when']==d['category']))
    for k,v in [('all',seen),('single',seen&(a[:,8]==1)),('multiple',seen&(a[:,8]>1))]:
        for past in [0,1]:
            for future in [0,1]:
                r.add(f'{k}_prior{past}_later{future}',v&((d['earlier']<=120)==past)&((d['later']<=120)==future))
if __name__=='__main__':analyze(OUT,study,25)
