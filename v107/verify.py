"""Standalone controlled comparison and frozen integration variants."""
from v105.history import ROOT,anchor,run,np,write,pd,details
from v107.train import OUT
from v85.verify import forecasts as plain
from v67.vote import swap,probabilities
from v19.bench import Boundary,reference,frame
from evaluate import blend_scores
from v12.text_margin import predict
INDIVIDUAL=ROOT/'results_v107/individual'
NAMES=['paired','veto','blend']
SPEC={'primary':'paired','anchor':'V102 different','controls':['veto','blend'],
   'rule':'Before adding context to V102 change only the one percent neural term. Keep the frozen blend99 and add one percent of the paired difference of query-standardized V107 and V85 gains. Recompute V12 and V67 exchange. Control vetoes V67 swaps if V107 disagrees, other control replaces the 1% with V107. All higher-level layers are held fixed.',
   'gate':'Improvement on early dates, D3 with >=3 positive folds, D4, late, total, weighted late and total, then stress and shift checks.'}
def forecasts(b,folder=OUT):
    name=b.d.name
    def load(k):return np.load(folder/f'{k}.npy',mmap_mode='r')
    d=b.d
    if name=='0':
        arr=np.empty((len(d.rows),2),np.float32)
        for i in [0,1]:
            idx=np.flatnonzero(d.fold==i)
            np.testing.assert_array_equal(d.rows[idx],np.load(ROOT/f'results_all_days/work/day0_fold{i}/split/test_rows.npy'))
            arr[idx]=load(f'half{i}')
    elif name in ('3','4'):
        days=np.load(ROOT/'cache/day_train.npy',mmap_mode='r')
        rows=np.flatnonzero(days>=3)
        idx=np.searchsorted(rows,d.rows)
        np.testing.assert_array_equal(rows[idx],d.rows)
        arr=load('late')[idx]
    else:arr=load('test' if name=='test' else 'day'+name)
    assert arr.shape==(len(d.rows),2) and np.isfinite(arr).all()
    return arr
def variants(b,a,base,v):
    z,w,w102=anchor(b,a,base,v)
    gain=forecasts(b).astype(float).prod(axis=1)
    old=plain(b).astype(float).prod(axis=1)
    from v70.consensus import heads
    p=heads(b).mean(0)
    ref=swap(b,b.v12,[p],1)
    veto=np.add.reduceat(gain*np.sign(ref-b.v12),b.starts)<=0
    d=b.d
    ph=np.load(ROOT/f'results_v9/text/phrase_train.npy',mmap_mode='r')[d.rows]
    def apply(x):
        ai=predict(d.group,d.item,x,ph)
        return w102+(swap(b,ai,[p],1)-ref)
    np.testing.assert_array_equal(apply(b.blend99),w102)
    new=blend_scores(d.group,d.incumbent,gain,.01)
    ctrl=blend_scores(d.group,d.incumbent,old,.01)
    return dict(v67=z,v81=w,v102=w102,paired=apply(b.blend99+(new-ctrl)),veto=w102+np.repeat(veto,b.sizes)*(b.v12-ref),blend=apply(new))
def individual():
    ref=reference()
    previous=pd.read_csv(ROOT/'results_v87/networks/per_query.csv.gz',float_precision='round_trip')
    names=['tiny107','action107','joint']
    records=[]
    for day in range(5):
        b=Boundary(day,labels=True)
        p,h=forecasts(b).astype(float).T
        q,k=plain(b).astype(float).T
        records.append(frame(b,dict(tiny107=p*h,action107=p,joint=(p*h+q*k)*.5,tiny85=q*k),ref))
        print(day,records[-1].tiny107.mean(),records[-1].tiny85.mean(),flush=True)
    df=pd.concat(records,ignore_index=True)
    np.testing.assert_allclose(df.tiny85,previous.set_index('query_index').loc[df.query_index,'tiny85'],atol=2e-15,rtol=0)
    df=df.merge(previous[['query_index','tiny6','tiny86']],on='query_index',validate='1:1')
    assert len(df)==31292
    INDIVIDUAL.mkdir(exist_ok=True,parents=True)
    df.to_csv(INDIVIDUAL/'per_query.csv.gz',index=False,float_format='%.17g')
    summary=[]
    for k in names:
        write(INDIVIDUAL/f'{k}.json',details(df.rename(columns={k:'candidate'})))
        for prior in ['tiny85','tiny6','tiny86']:
            s=details(df.drop(columns='v15').rename(columns={k:'candidate',prior:'v15'}))
            for dt,stat in [*s['days'].items(),*[(x,s[x]) for x in ('all','late','early','contacts')]]:
                delta=stat['vs_v15']
                summary.append(dict(model=k,reference=prior,period=dt,n=stat['n'],ndcg=stat['candidate'],prior=stat['v15'],
                  delta=delta['mean'],low95=delta['ci95'][0],high95=delta['ci95'][1],weighted_delta=stat['weighted_vs_v15']['mean']))
    tab=pd.DataFrame(summary)
    tab.to_csv(INDIVIDUAL/'matched.csv',index=False)
    print(tab[(tab.period=='all')|(tab.period=='late')].to_string(index=False))
if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser();cli.add_argument('mode',choices=['individual','ensemble'])
    if cli.parse_args().mode=='individual':individual()
    else:run('v107/verify.py',SPEC,variants,OUT,NAMES)
