"""Additional title terms preferred in a set of listings actually viewed in the previous week."""
import numpy as np, pandas as pd, json
from v33.exposure import ROOT,run,baseline,digest,reference,Boundary,array,write,frame,report,details
from v31.intent import OUT as WORDS,encode_raw
from v39.rewrite import variants as carry
OUT=ROOT/'results_v40/implicit'
SPEC={'primary':'implicit','hypothesis':'An unseen title that shares a distinguishing term with another recently viewed listing may satisfy an omitted requirement, when the term is not already in the search. Restrict to the same search and use only historical item view counts and time.',
      'terms':'V31 tokenization. Query words removed. Estimated excess views of other listings sharing the term above random occupancy given number of seen listings. Use best term and shrink common terms, support from single or multiple listings.',
      'controls':'Require corroboration by two other viewed listings, or consistency in price. No current clicks used.',
      'decision':'Require positive early, D3 >=3 winning parts, D3 and D4 individually positive and weighted late and overall positive.'}
def variants(b,a,base):
    part='test' if b.d.name=='test' else 'train'
    if not (WORDS/f'{part}_modifiers.npy').exists():encode_raw(part)
    mods=np.load(WORDS/f'{part}_modifiers.npy',mmap_mode='r')
    seen=a[:,8]>0
    any_=np.logical_or.reduceat(seen,b.starts)
    g=np.repeat(np.arange(len(b.sizes)),b.sizes)
    use=np.flatnonzero(any_[g])
    title=mods[b.d.rows[use]]
    row,col=np.nonzero(title)
    key=(g[use[row]].astype('int64')<<32)+title[row,col]
    row=use[row]
    _,k,n=np.unique(key,return_inverse=True,return_counts=True)
    size=b.sizes[g[row]]
    old=seen[row].astype(float)
    rec=np.exp(-np.nan_to_num(a[row,10],nan=168)/120)
    sw=old*(.65+.35*rec)*(1+.2*(a[row,8]>=2))
    views=np.bincount(k,weights=sw,minlength=len(n))[k]-sw
    group_weight=np.bincount(g,weights=seen,minlength=len(b.sizes))[g[row]]
    count=np.bincount(k,weights=old,minlength=len(n))[k]-old
    prices=np.log1p(a[row,1])
    avg_price=(np.bincount(k,weights=sw*prices,minlength=len(n))[k]-sw*prices)/np.maximum(views,.01)
    distance=np.abs(prices-avg_price)
    expected=np.maximum(0,n[k]-1)*group_weight/np.maximum(size-1,1)
    select=(old==0)&(views>0)&(size>=5)&(n[k]<=.65*size)
    score=select*np.clip((views-expected)/np.sqrt(.8+expected),0.,1.65)
    def align(x):
        ans=np.zeros(len(g))
        np.maximum.at(ans,row,x)
        return .115*ans
    return dict(implicit=align(score),multiple_seen=align(score*(count>=2)),priced=align(score*np.exp(-distance/.65)))
def compare39(f,names,out):
    prior=pd.read_csv(ROOT/'results_v39/rewrite/per_query.csv.gz',usecols=['query_index','retain'],float_precision='round_trip').set_index('query_index')
    np.testing.assert_allclose(f.v39,prior.loc[f.query_index,'retain'],atol=2e-15,rtol=0.)
    report(f,names,out)
    against={}
    for k in names:
        s=details(f.drop(columns='v15').rename(columns={'v39':'v15',k:'candidate'}))
        against[k]=json.loads(json.dumps(s).replace('v15','v39'))
        print(k,'vs V39', [round(row['vs_v15']['mean']*1e6,1) for row in s['days'].values()],s['fold_wins'],*[round(s[h][j]['mean']*1e6,1) for h in ('all','late') for j in ('vs_v15','weighted_vs_v15')],flush=True)
    write(out/'against_v39.json',against)
def sample39(b):
    a,v=baseline(b)
    base=b.predict(.25)[0]
    return a,base,v+carry(b,a,base)['retain']
def experiment(file,spec,fn,out):
    frozen={**spec,'sha256':digest(ROOT/file)}
    if (out/'choice.json').exists():assert json.loads((out/'choice.json').read_text())==frozen
    write(out/'choice.json',frozen)
    ref=reference();rows=[]
    for day in range(5):
        b=Boundary(day,labels=True)
        a,base,v=sample39(b)
        updates=fn(b,a,base)
        rows.append(frame(b,dict(v39=v,**{k:v+s for k,s in updates.items()}),ref))
        del a,b
    compare39(pd.concat(rows,ignore_index=True),list(updates),out)
if __name__=='__main__':experiment('v40/implicit.py',SPEC,variants,OUT)
