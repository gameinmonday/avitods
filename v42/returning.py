"""A repeated action is stronger evidence of an item preference when alternatives were also viewed."""
from v40.implicit import ROOT,digest,reference,Boundary,array,write,frame,report,details,variants as implicit,sample39
import pandas as pd,numpy as np,json
OUT=ROOT/'results_v42/returning'
SPEC={'primary':'returning','motivation':'D0-2 calibrated mass on viewed items: 0.94 of 0.6-softmax expected gain when seen once vs 1.16 after two and 1.37 after four to five views. The slate may include multiple viewed items. A single view in a comparison set carries less information than a return to one specific listing.',
 'rule':'Model additional visits beyond the first. Dampen bonus if there is just one viewed listing; discount singly seen alternatives only when a repeatedly viewed item is present.',
 'controls':'Increase for all revisited listings and relative change only among viewed candidates.',
 'gate':'Require D3 and D4 gains, at least three positive D3 folds, pooled and weighted late and early improvements.'}
def variants(b,a,base):
    n=np.nan_to_num(a[:,8],nan=0.).astype(float)
    def rp(x):return np.repeat(x,b.sizes)
    seen=n>0
    count=rp(np.add.reduceat(seen.astype(float),b.starts))
    extra=np.log2(n.clip(1.,6.))
    best=rp(np.maximum.reduceat(extra,b.starts))
    add=.155*extra**.67
    relative=(add-rp(np.add.reduceat(add,b.starts))/np.maximum(count,1))*seen
    main=np.where(count>=2,add,.55*add)-.055*((n==1)&(best>0))
    return dict(returning=main,extra=add,relative=relative)

def sample40(b):
    a,base,v=sample39(b)
    return a,base,v+implicit(b,a,base)['implicit']

def compare40(f,names,out):
    prior=pd.read_csv(ROOT/'results_v40/implicit/per_query.csv.gz',usecols=['query_index','implicit'],float_precision='round_trip').set_index('query_index')
    np.testing.assert_allclose(f.v40,prior.loc[f.query_index,'implicit'],atol=2e-15,rtol=0.)
    report(f,names,out)
    against={}
    for k in names:
        s=details(f.drop(columns='v15').rename(columns={'v40':'v15',k:'candidate'}))
        against[k]=json.loads(json.dumps(s).replace('v15','v40'))
        print(k,'vs V40', [round(row['vs_v15']['mean']*1e6,1) for row in s['days'].values()],s['fold_wins'],*[round(s[h][j]['mean']*1e6,1) for h in ('all','late') for j in ('vs_v15','weighted_vs_v15')],flush=True)
    write(out/'against_v40.json',against)
def experiment(file,spec,fn,out):
    frozen={**spec,'sha256':digest(ROOT/file)}
    if (out/'choice.json').exists():assert json.loads((out/'choice.json').read_text())==frozen
    write(out/'choice.json',frozen)
    ref=reference();rows=[]
    for day in range(5):
        b=Boundary(day,labels=True)
        a,base,v=sample40(b)
        updates=fn(b,a,base)
        rows.append(frame(b,dict(v40=v,**{k:v+s for k,s in updates.items()}),ref))
        del a,b
    compare40(pd.concat(rows,ignore_index=True),list(updates),out)
if __name__=='__main__':experiment('v42/returning.py',SPEC,variants,OUT)
