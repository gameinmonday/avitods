"""Match the original and new seeds in both forms of DeepSets. Keep the old shortlist and rescale."""
from copy import copy
from v82.protect import ROOT,write,baseline,changes,np,evaluate,pd
from v74.hash_bag import shortlist,update_shortlist,pipeline
from v89.rebuild import data,COL
from v92.seeds import SPEC,OUT,WINDOWS
from evaluate import standardize_by_query,PreparedNDCG,paired_delta
NAMES=['bag','control','twelve','matched_old','matched_price']
def branch(d,kind):
    def pred(stage):return np.load(OUT/stage/(kind+'.npy'),mmap_mode='r')
    if d.name=='0':
        x=np.empty(len(d.rows),np.float32)
        for j in [0,1]:
            pos=np.flatnonzero(d.fold==j)
            np.testing.assert_array_equal(d.rows[pos],np.load(ROOT/WINDOWS[f'half{j}']/'split/test_rows.npy'))
            x[pos]=pred(f'half{j}')
        return x
    if d.name in ('3','4'):
        rows=np.flatnonzero(np.load(ROOT/'cache/day_train.npy',mmap_mode='r')>=3)
        ix=np.searchsorted(rows,d.rows)
        np.testing.assert_array_equal(rows[ix],d.rows)
        return pred('late')[ix]
    return pred('test' if d.name=='test' else 'day'+d.name)
def variants(b,a,base,v):
    d=b.d;z,p=baseline(b,a,base,v)
    w=z+changes(d.group,a)[0]['two_days']
    phase='test' if d.name=='test' else 'train'
    phrase=np.load(ROOT/f'results_v9/text/phrase_{phase}.npy',mmap_mode='r')[d.rows]
    price0,proxy=data(d)
    base0=d.raw[:,COL]
    base1=branch(d,'original').astype(float)
    price1=branch(d,'price').astype(float)
    keep=shortlist(d,proxy)
    old=pipeline(b,d.incumbent,p,phrase)
    result=dict(v67=z,v81=w,matched_old=base1,matched_price=price1)
    def update(s):
        changed=copy(b);cn=changed.d=copy(d);cn.z=d.z.copy();cn.raw=d.raw.copy()
        cn.raw[:,COL]=s
        cn.z[:,COL]=standardize_by_query(d.group,s)
        anchor,_=cn.reconstruct()
        hard=update_shortlist(d,anchor,keep)
        cn.raw[:,-1]=hard
        cn.z[:,-1]=standardize_by_query(d.group,hard)
        _,v3=cn.reconstruct()
        now=pipeline(changed,v3,p,phrase)
        return w+(now-old)
    result.update(bag=update(.5*(base0+price1)),control=update(.5*(base0+base1)),
                  twelve=update(.25*(base0+base1+price0+price1)))
    return result
def compare_pairs():
    frame=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    old=pd.read_csv(ROOT/'results_v89/peer/per_query.csv.gz',float_precision='round_trip',usecols=['query_index','original_net','price_net','peer'])
    x=frame.merge(old,on='query_index',validate='1:1',how='left')
    assert len(x)==31292 and x.price_net.notna().all()
    report=[]
    for l,r in [('price_net','original_net'),('matched_price','matched_old'),('bag','control'),('peer','v81'),('twelve','v81')]:
        for k,y in [*x.groupby('day'),('all',x),('late',x[x.day>=3]),('contacts',x[x.n_contacts>0])]:
            diff=paired_delta(y[l],y[r])
            report.append(dict(period=k,model=l,reference=r,n=len(y),ndcg=y[l].mean(),prior=y[r].mean(),
                       delta=diff['mean'],low=diff['ci95'][0],high=diff['ci95'][1]))
    tab=pd.DataFrame(report)
    tab.to_csv(OUT/'matched.csv',index=False)
    print(tab[tab.period=='all'].to_string(index=False))
if __name__=='__main__':
    evaluate('v92/rebuild.py',SPEC,variants,OUT,NAMES)
    compare_pairs()
