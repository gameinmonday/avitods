"""Carry forward earlier relative appeal in a matched search with partial or full overlap."""
import numpy as np,pandas as pd,json
from v28.common import ROOT,array,restore,reference,frame,digest,write,Boundary
from v19.bench import report,details
from v30.fresh import signals
from v20.recent import previous
OUT=ROOT/'results_v33/exposure'
SPEC={'name':'exposure','base':'V30',
      'development':'Inspect D0-2 discrepancies of V30 vs IDCG-weighted gain in recent repeats. Relative change between previous and current V15 was substantially negatively associated with residual gain. Full list repeats showed a stronger gradient.',
      'safeguard':'Use strictly earlier ages as V20. Use previous model scores only within the same split on D0 and D3 to avoid contamination from OOF choices. In test V15 is fixed. No previously corrected scores used.',
      'primary':'Partial carryover of the raw V15 estimate for similar-context repeats. Full overlap favored. Skip previously viewed and incompatible histories.',
      'diagnostics':['Percentile carryover is target-free even across folds','Additional log ratio of raw pCTR among full-overlap repeats'],
      'gate':'D3 and D4 both positive, 3/5 folds on D3, weighted late and pooled positive. All data has been reused.'}
def variants(b,a,base,prev_valid=None):
    prev,valid,dt=previous(b,a) if prev_valid is None else prev_valid
    consistent=(a[:,9]==a[prev,9])&(np.nan_to_num(a[:,13])==np.nan_to_num(a[prev,13]))
    eligible=valid&(a[:,8]==0)&consistent
    share=np.repeat(np.add.reduceat(valid.astype(int),b.starts)/b.sizes,b.sizes)
    factor=eligible*np.interp(share,[0,.3,.65,.95,1.],[.19,.28,.33,.52,.62])
    if b.d.name in ('0','3'): safe=b.d.fold==b.d.fold[prev]
    else:safe=True
    factor*=np.interp(dt,[0,600,1800,3600],[1.,1.,.78,.55])
    shift=safe*factor*np.clip(base[prev]-base,-1.2,1.2)
    rank=factor*np.clip(2.65*(a[prev,16]-a[:,16]),-1.2,1.2)
    log_ratio=np.log((a[prev,0].astype(float)+.001)/(a[:,0]+.001))
    change=np.clip(2.5*log_ratio,-.65,.65)*factor*(share>=.9)
    return dict(exposure=shift,percentile=rank,matched_change=change)

def baseline(b):
    v=restore(b)[0]
    a=array(b)
    return a,v+signals(a)['fresh']

def compare30(f,names,out):
    prior=pd.read_csv(ROOT/'results_v30/fresh/per_query.csv.gz',usecols=['query_index','fresh'],float_precision='round_trip').set_index('query_index')
    np.testing.assert_allclose(f.v30,prior.loc[f.query_index,'fresh'],atol=2e-15,rtol=0.)
    report(f,names,out)
    against={}
    for k in names:
        s=details(f.drop(columns='v15').rename(columns={'v30':'v15',k:'candidate'}))
        against[k]=json.loads(json.dumps(s).replace('v15','v30'))
        print(k,'vs V30', [round(row['vs_v15']['mean']*1e6,1) for row in s['days'].values()],s['fold_wins'],*[round(s[h][j]['mean']*1e6,1) for h in ('all','late') for j in ('vs_v15','weighted_vs_v15')],flush=True)
    write(out/'against_v30.json',against)

def run(file,spec,fn,out):
    write(out/'choice.json',{**spec,'sha256':digest(ROOT/file)})
    ref=reference();rows=[]
    for day in range(5):
        b=Boundary(day,labels=True)
        a,v=baseline(b)
        updates=fn(b,a,b.predict(.25)[0])
        rows.append(frame(b,dict(v30=v,**{k:v+s for k,s in updates.items()}),ref))
        del a,b
    compare30(pd.concat(rows,ignore_index=True),list(updates),out)
if __name__=='__main__':run('v33/exposure.py',SPEC,variants,OUT)
