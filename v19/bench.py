"""Common validation harness. Reconstruct V15 exactly, keep every scored query and paired deltas."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from evaluate import PreparedNDCG, paired_delta, group_starts
from v15.metric_boundary import Boundary
from v15.boundary_audit import data

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v19'
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,ensure_ascii=False)+'\n')
    tmp.replace(path)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def array(b,block='X',directory='cache'):
    split='test' if b.d.name=='test' else 'train'
    return np.load(ROOT/directory/f'{block}_{split}.npy',mmap_mode='r')[b.d.rows]

def ratio(delta,w):
    x=np.asarray(delta)
    d=np.average(x,weights=w)
    err=1.96*np.sqrt(len(w)/(len(w)-1)*np.sum((w*(x-d))**2))/w.sum()
    return dict(mean=float(d),ci95=[float(d-err),float(d+err)])

def summary(x):
    delta=x.candidate-x.v15
    w=np.clip(x.pooled_odds.to_numpy(),.2,5.)
    return dict(n=len(x),candidate=float(x.candidate.mean()),v15=float(x.v15.mean()),
                blend99=float(x.blend99.mean()),vs_v15=paired_delta(x.candidate,x.v15),
                vs_blend99=paired_delta(x.candidate,x.blend99),
                wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum()),
                weighted_candidate=float(np.average(x.candidate,weights=w)),
                weighted_vs_v15=ratio(delta,w),weighted_vs_blend99=ratio(x.candidate-x.blend99,w))

def details(x):
    folds={str(f):summary(g) for f,g in x[x.day==3].groupby('fold')}
    return dict(days={str(f):summary(g) for f,g in x.groupby('day')},all=summary(x),forward=summary(x[x.day>0]),
                early=summary(x[x.day<3]),late=summary(x[x.day>=3]),folds=folds,
                fold_wins=sum(1 for f in folds.values() if f['vs_v15']['mean']>1e-14),
                contacts=summary(x[x.n_contacts>0]),clicks=summary(x[x.n_contacts==0]))

def frame(b,versions,ref):
    d=b.d
    m=PreparedNDCG(d.group,d.item,d.y)
    ok=m.ideal>0
    x=ref[ref.day==int(d.name)].set_index('query_index').loc[m.group_ids[ok]].reset_index()
    np.testing.assert_array_equal(x.fold,d.fold[b.starts][ok])
    np.testing.assert_allclose(x.v15,m.per_query(b.predict(.25)[0])[ok],atol=2e-15,rtol=0)
    for name,pred in versions.items():
        assert name not in x
        x[name]=m.per_query(pred)[ok]
    return x

def report(x,names,out):
    assert len(x)==31292
    x.to_csv(out/'per_query.csv.gz',index=False,float_format='%.17g')
    for k in names:
        stats=details(x.rename(columns={k:'candidate'}))
        print(k,round(stats['all']['candidate'],9),[round(s['vs_v15']['mean']*1e6,1) for s in stats['days'].values()],
              'folds',stats['fold_wins'],'delta,shift,late,late shift',*[round(stats[scope][base]['mean']*1e6,1) for scope in ['all','late'] for base in ('vs_v15','weighted_vs_v15')], flush=True)
        write(out/(k+'.json'),stats)

def reference():
    df=data()[0].rename(columns={'candidate':'v15'})
    return df[['query_index','day','fold','n_contacts','v12','v3','v15','blend99','pooled_odds']]

def run(source,out,spec,callback):
    spec={**spec,'sha256':digest(Path(source))}
    out.mkdir(exist_ok=True,parents=True)
    if (out/'choice.json').exists() and json.loads((out/'choice.json').read_text())!=spec:
        raise ValueError('Frozen spec differs. Create a new experiment.')
    write(out/'choice.json',spec)
    ref=reference()
    frames=[]
    for day in range(5):
        b=Boundary(day,labels=True)
        pred=callback(b,b.predict(.25)[0])
        if frames: assert list(pred)==names
        names=list(pred)
        frames.append(frame(b,pred,ref))
        print(day, {n:round(float((frames[-1][n]-frames[-1].v15).mean())*1e6) for n in names}, flush=True)
        del b,pred
    report(pd.concat(frames,ignore_index=True),names,out)
