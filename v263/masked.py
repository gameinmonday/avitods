"""Recompute the V254 attention correction and the new V6 votes for the same masks."""
import json
from v263.stack import OUT,NAMES,combine,forecasts,np,pd,digest
from v254.masked import values
from v250.masked import evaluate,CUTS
from v258.stack import shifts,devices,changes,read,predictions,ordered
from v233.base import CACHE as ORIGINAL, OUT as SOURCE
from v241.rescore import inputs,checkpoints,recompute,tiny


def refreshed(b,a,key,ix,small):
    prior=forecasts(b,key=='gap')[:,ix]
    archive=read('gap' if key=='gap' else key[1])[ix]
    data=inputs(small)
    models=[tiny.load_checkpoint(p) for p in checkpoints(key=='gap')]
    fields=a[ix,:11].copy()
    hp={};terms={};audit={}
    for cut in CUTS:
        changed,hidden=recompute(small,fields,data,cut)
        p=prior.copy()
        changed_slate=np.logical_or.reduceat(hidden,small.starts)
        rows=np.flatnonzero(np.repeat(changed_slate,small.sizes))
        test_rows=rows if cut else np.arange(min(16384,len(ix)))
        for k,(model,spec) in enumerate(models):
            q=tiny.predict_proba(model,spec,changed,test_rows)
            if cut:p[k,rows]=q
            else:np.testing.assert_allclose(q,p[k,test_rows],rtol=2.e-5,atol=2.e-7)
        hp[cut]=p
        v=fields.copy()
        v[hidden,8]=0.
        terms[cut]=changes(v,archive)['demand']
        audit[str(cut)]=dict(hidden=int(hidden.sum()),queries=int(changed_slate.sum()),rows=len(rows),
                mean_abs_delta=float(abs(p[:,:,2]-prior[:,:,2]).mean()))
    assert audit==json.loads((OUT.parents[1]/f'results_v241/rescore/{key}_inputs.json').read_text())
    return hp,terms


def factory(b,a,key,ix,small):
    p,demand=refreshed(b,a,key,ix,small)
    penalty=shifts(b,a,devices(b))['penalty'][ix]
    path=ORIGINAL/f'{key}_views.npy'
    assert digest(path)==json.loads((SOURCE/f'{key}_views.json').read_text())['sha256']
    mat=np.load(path,mmap_mode='r')
    nn=values(b,a,key,ix,small)
    counter=iter(enumerate(mat))
    def predict(s248,cut):
        i,s225=next(counter)
        assert cut==(CUTS[(i-1)%len(CUTS)] if i else 0)
        methods,match,_=predictions(small,s225,demand[cut],penalty,p[cut],ordered)
        np.testing.assert_array_equal(match,s248)
        result=combine(small,s248,methods['review'],nn[cut],p[cut])
        result['entry']=methods['review']
        return result
    return predict


if __name__=='__main__':
    def fn(b,a,key,ix,small):
        pred=factory(b,a,key,ix,small)
        def run(s,cut):
            r=pred(s,cut)
            return {k:r[k] for k in NAMES}
        return run
    evaluate(OUT,NAMES,fn)
