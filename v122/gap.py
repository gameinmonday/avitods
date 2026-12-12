"""A negative adjustment preserves relative order below the protected first item.
The new ten equal the V109 winner followed by the first nine remaining V118 rows.
"""
from pathlib import Path
import json,argparse
from v99 import shift as s
from v99.shift import np,pd
from v27.uncertainty import ci
from evaluate import PreparedNDCG
OUT=s.PROJECT/'results_v122/gap'

def hold_first(a,b):
    assert a.shape==b.shape and a.shape[-1]==10
    # Discard a duplicate of the original first-place index, if present.
    skip=b==a[...,:1]
    assert not skip[...,1:].sum(axis=-1).max()>1
    result=np.empty_like(a)
    result[...,:1]=a[...,:1]
    result[...,1:]=np.where(np.maximum.accumulate(skip[...,:-1],axis=-1),b[...,1:],b[...,:-1])
    return result
def main(work,dst):
    old=dst/'shift109/veto.npy';new=dst/'shift118/intermittent.npy'
    prev=s.PROJECT/'results_v118/gap'
    if not (prev/'audit.json').exists():prev=s.PROJECT/'v118/reference/gap'
    audit=json.loads((prev/'audit.json').read_text())
    assert s.sha(old)==audit['v109_sha256'] and s.sha(new)==audit['sha256']
    y=np.load(s.PROJECT/'cache/y_train.npy',mmap_mode='r')[np.load(work/'provenance/test_rows.npy')]
    g=np.load(dst/'cache/g_test.npy');item=np.load(dst/'cache/item_test.npy')
    m=PreparedNDCG(g,item,y)
    ok=m.ideal>0
    cl=pd.read_csv(s.PROJECT/'results_v21/audit/clusters.csv.gz',usecols=['query_index','day','component'])
    full=np.load(s.PROJECT/'cache/g_train.npy',mmap_mode='r')[np.load(work/'provenance/test_rows.npy')]
    groups=cl[cl.day==4].set_index('query_index').loc[full[m.starts[ok]],'component'].to_numpy()
    assert len(np.unique(groups))==3623 and len(groups)==6397
    a,b=[np.load(p,mmap_mode='r') for p in (old,new)]
    c=hold_first(a,b)
    assert np.array_equal(c[:,:,0],a[:,:,0])
    def calc(z):
        z=z[:,ok]
        target=np.where(z==s.ENC_PAD,0,y[m.starts[ok,None]+np.where(z==s.ENC_PAD,0,z)])
        x=(target@m.discount)/m.ideal[ok]
        reps=x[1:].reshape(s.MASKS,len(s.CUTS),-1)
        weighted=np.einsum('s,rsq->rq',s.SHARES,reps).mean(axis=0)
        return dict(full=x[0],test_mix=weighted,**dict(zip(map(str,s.CUTS),reps.mean(axis=0))))
    old_scores,new_scores,selected=map(calc,(a,b,c))
    control=pd.read_csv(prev/'paired.csv',dtype={'scenario':str},float_precision='round_trip')
    control=control.query("reference=='v109' and stratum=='all'").set_index('scenario')
    rows=[]
    for key,z in selected.items():
        before,after=old_scores[key],new_scores[key]
        np.testing.assert_allclose([before.mean(),after.mean()],[control.loc[key,'reference_ndcg'],control.loc[key,'ndcg']],atol=2e-15,rtol=0)
        r=ci(z-before,np.ones(len(groups)),groups)
        rows.append(dict(scenario=key,model='winner',reference='v109',n=len(groups),ndcg=z.mean(),reference_ndcg=before.mean(),
                   delta=r['mean'],low95=r['ci95'][0],high95=r['ci95'][1],wins=int((z>before+1e-14).sum()),losses=int((z<before-1e-14).sum())))
    table=pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True,parents=True)
    table.to_csv(OUT/'paired.csv',index=False)
    print(table.head(2).to_string(index=False))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--isolated',type=Path,default=Path('/tmp/scoring98'))
    parser.add_argument('--work',type=Path,default=Path('/tmp/gap98'))
    args=parser.parse_args()
    main(args.work,args.isolated)
