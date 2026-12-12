"""Train paired five-seed ensembles before any evaluation on future dates."""
from v239.model import np,torch,fit,combine,SEEDS,EPOCHS
from v239.material import ROOT,OUT,history,TERMS
from v233.base import write,digest
from time import perf_counter
import resource,sys,json
DIR=OUT/'learn'
SOURCES=['v239/diagnose.py','v239/material.py','v239/model.py','v239/train.py','v238/assign.py',
         'v238/assign.cpp','v238/material.py','v237/diagnose.py','v233/base.py']
def recipe(h):
    return dict(days=list(range(h)),epochs=EPOCHS,seeds=SEEDS,features=TERMS,
      sources={p:digest(ROOT/p) for p in SOURCES})
def load(h):
    frame=json.loads((DIR/f'model_{h}.json').read_text())
    assert frame['recipe']==recipe(h)
    frame['table']=np.array(frame['table'])
    return frame

def run(targets):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    records=[]
    t0=perf_counter()
    DIR.mkdir(exist_ok=True,parents=True)
    for h in range(1,max(targets)+1):
        records.append(history(h-1))
        if h not in targets:continue
        path=DIR/f'model_{h}.json'
        if path.exists():
            load(h)
            print('reused',h,flush=True)
            continue
        data,table,n=combine(records)
        counts={k:dict(n=int(len(v['sizes'])),rows=len(v['x']),events=v['count'].sum(0).tolist()) for k,v in data.items()}
        print('data',h,n,counts,'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
        trained={}
        for name,transfer in [('multi',True),('control',False)]:
            trained[name]=[]
            for seed in SEEDS:
                r=fit(data,n,seed,transfer)
                trained[name].append(r)
                print(h,name,seed,'loss',r['loss'][-1],'elapsed',perf_counter()-t0,
                      'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
        write(path,dict(recipe=recipe(h),table=table.tolist(),tasks=counts,**trained))
        del data,table,trained
if __name__=='__main__':run([int(t) for t in sys.argv[1:]] or [1,2])
