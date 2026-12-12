"""Sensitivity to recomputing the new veto's V6 forecasts after masking item views.

Upstream V225 remains the shared V233 masked archive. Only the V241 veto changes.
"""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pandas as pd
import torch
from v6 import tiny
from v6.tiny_data import cache_signature
from v241.guard import forecasts,proposals,changes,variants,OUT,read,ROOT
from v233.masked import CUTS,sample,report
DEST=OUT.parent/'rescore'
NAMES=['demand','double']

def inputs(small):
    signature=cache_signature(ROOT/'data/train.csv.gz')
    folder=ROOT/'v6/tiny/cache'/signature
    assert (folder/'names.json').is_file(),folder
    fields={name:np.load(folder/f'{name}.npy',mmap_mode='r')[small.d.rows]
            for name in ['x','q','t','cat','group']}
    data=SimpleNamespace(names=json.loads((folder/'names.json').read_text()),**fields)
    np.testing.assert_array_equal(np.flatnonzero(data.group[1:]!=data.group[:-1])+1,small.starts[1:])
    return data

def recompute(small,a,data,cut):
    x=data.x.copy()
    j=data.names.index
    visible=a[:,8]>0
    hide=visible&(a[:,10]<cut)
    np.testing.assert_array_equal(x[:,j('seen_item')],visible)
    for k in ['item_views_log','seen_item','item_view_share','item_recency']:x[hide,j(k)]=0
    x[hide,j('recent_item_vs_category')]=-x[hide,j('category_recency')]
    remain=(visible&~hide).astype(float)
    share=np.add.reduceat(remain,small.starts)/small.sizes
    x[:,j('seen_item_query_share')]=np.repeat(share.astype(np.float32),small.sizes)
    if cut==0:np.testing.assert_array_equal(x,data.x)
    return SimpleNamespace(**dict(vars(data),x=x)),hide

def checkpoints(gap):
    if gap:
        return [Path('/tmp/gap98/gap_networks')/f'{k}.pt' for k in [20262,67031,67049]]
    return [ROOT/'v6/tiny/tiny_valid.pt',*[ROOT/f'results_v67/bag/seed{k}/late.pt' for k in [67031,67049]]]

def factory(b,a,key,ix,small):
    reference=forecasts(b,key=='gap')[:,ix]
    archive=read('gap' if key=='gap' else key[1])[ix]
    data=inputs(small)
    models=[tiny.load_checkpoint(p) for p in checkpoints(key=='gap')]
    fields=a[ix,:11].copy()
    hp={};terms={};audit={}
    for cut in CUTS:
        changed,hidden=recompute(small,fields,data,cut)
        p=reference.copy()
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
                mean_abs_delta=float(abs(p[:,:,2]-reference[:,:,2]).mean()))
    (DEST/f'{key}_inputs.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('updated',key,flush=True)
    def predict(base,cut):
        p=proposals(small,base,terms[cut])
        r=variants(p,hp[cut])[0]
        return {k:r[k] for k in NAMES}
    return predict

def run():
    DEST.mkdir(exist_ok=True,parents=True)
    refs={};ids={}
    for key in ['gap','d3','d4']:
        a,ids[key]=sample(key,factory,OUT,NAMES)
        refs[key]=dict(a,v183=a['demand'])
        print('collected',key,flush=True)
    for key in ['gap','d3','d4','late']:
        t,r=report(refs,ids,['double'],['d3','d4'] if key=='late' else [key])
        t=pd.DataFrame(t).rename(columns={'v183':'v240'})
        r=pd.DataFrame(r).rename(columns={'v183':'v240'})
        check=pd.read_csv(OUT.parent/f'checks/{key}_masks_vs_v240.csv')
        np.testing.assert_allclose(r.v240,check[check.model=='double'].v240,atol=2.e-15,rtol=0.)
        t.to_csv(DEST/f'{key}_vs_v240.csv',index=False)
        r.to_csv(DEST/f'{key}_masks_vs_v240.csv',index=False)
        print(key,'positive',int((r.delta>0).sum()))
        print(t[t.scenario=='test_mix'][['model','ndcg','delta','low95','high95','contact_delta']].round(7))
if __name__=='__main__':
    torch.set_num_threads(1)
    run()
