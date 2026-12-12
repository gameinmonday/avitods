"""Fit the posterior policy on all five out-of-fold training days."""
from v238.material import history,NAMES
from v238.model import fit,report
from v238.predict import MODEL
from v233.base import ROOT,digest,write
from time import perf_counter
import resource

def run():
    data=[]
    start=perf_counter()
    for k in range(5):
        data.append(history(k))
        print('history',k,perf_counter()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    m=fit(data)
    paths=['v238/assign.cpp','v238/assign.py','v238/material.py','v238/model.py','v238/refine.py','v238/predict.py',
           'v238/train.py','v237/diagnose.py','v233/base.py','results_v238/slate/choice.json',
           'results_v233/manifest.json']
    MODEL.parent.mkdir(exist_ok=True,parents=True)
    write(MODEL,dict(features=NAMES,summary=report(m),days=list(range(5)),
        source={p:digest(ROOT/p) for p in paths},
        **{k:m[k].tolist() for k in ['coef','posterior','table']}))
    print('fit',m['n'],m['contacts'],m['tail'],m['iterations'],perf_counter()-start,
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
if __name__=='__main__':run()
