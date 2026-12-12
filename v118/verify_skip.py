"""Verify the deployed no-text implementation against the full analytical path on all dates."""
from types import SimpleNamespace as NS
from unittest.mock import patch
from scipy.stats import t
import json
from v118.trajectory import ROOT,OUT,np,history
from v118.chain import corrections,pd,write,group_starts,ci
from v118.skip import adjustment

def verify(part):
    g=np.load(ROOT/f'cache/g_{part}.npy',mmap_mode='r')
    a=np.load(ROOT/f'cache/X_{part}.npy',mmap_mode='r')
    d=np.load(ROOT/f'cache/day_{part}.npy',mmap_mode='r')
    out={}
    for day in np.unique(d):
        ix=np.flatnonzero(d==day)
        s=group_starts(g[ix])
        b=NS(d=NS(name=part,group=g[ix],rows=ix),starts=s,sizes=np.diff(np.r_[s,len(ix)]))
        x=a[ix]
        analytical=corrections(x,history(b,x))['intermittent']
        load=np.load
        def numeric_only(path,*args,**kwargs):
            assert 'nn_cache' not in str(path)
            return load(path,*args,**kwargs)
        with patch.object(np,'load',new=numeric_only):
            deployed=adjustment(b,x)
        np.testing.assert_array_equal(analytical,deployed)
        assert ((deployed<=0)&(deployed>=-.32)).all()
        assert np.all(x[deployed!=0,8]==0)
        fragment=str(day) if part=='train' else f'test{day}'
        ref=json.loads((OUT/f'coverage_{fragment}.json').read_text())['intermittent']
        rows=int(np.count_nonzero(deployed))
        eligible=int(np.logical_or.reduceat(deployed!=0,s).sum())
        assert ref==dict(rows=rows,queries=eligible)
        out[str(day)]=dict(rows=len(ix),changes=rows,affected_queries=eligible,exact=True)
    return out

def sensitivity():
    frame=pd.read_csv(OUT/'per_query.csv.gz',float_precision='round_trip')
    clusters=pd.read_csv(ROOT/'results_v21/audit/clusters.csv.gz',usecols=['day','query_index','component'])
    frame=frame.merge(clusters,on=['day','query_index'],validate='1:1')
    assert len(frame)==31292
    records=[]
    for scope,x in [('all',frame),('late',frame[frame.day>=3])]+[(f'omit_{j}',frame[frame.day!=j]) for j in range(5)]:
        g=pd.MultiIndex.from_frame(x[['day','component']])
        d=(x.intermittent-x.v109).to_numpy()
        row=ci(d,np.ones(len(d)),g)
        df=row['clusters']-1
        sigma=(row['ci95'][1]-row['mean'])/t.ppf(.975,df)
        rr=t.ppf(1-.025/3,df)*sigma
        records.append(dict(period=scope,n=len(d),delta=row['mean'],lo95=row['ci95'][0],hi95=row['ci95'][1],
                low_after_three=row['mean']-rr,high_after_three=row['mean']+rr,wins=int((d>1e-14).sum()),losses=int((d< -1e-14).sum())))
    check=pd.DataFrame(records)
    check.to_csv(OUT/'sensitivity.csv',index=False)
    print(check.to_string(index=False))

if __name__=='__main__':
    records={part:verify(part) for part in ('train','test')}
    write(OUT/'no_text.json',records)
    print(records)
    sensitivity()
