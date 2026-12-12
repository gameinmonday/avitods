"""Reproduce full-history V205 transfer comparisons against both V183 and V201."""
from v205.coupled import OUT,PRIOR,NAMES,signals,candidates,codes,np,pd
from v200.evaluate import source,observe,compare
if __name__=='__main__':
    b,a,base,m,ok,meta=source('gap')
    out=OUT.parent/'gap'
    out.mkdir(exist_ok=True,parents=True)
    ref,result=candidates(b,base,signals(b,a,codes()[b.d.rows]))
    prior=observe(b,m,ok,ref)
    before=observe(b,m,ok,base)
    check=pd.read_csv(PRIOR.parent/'gap/full.csv').set_index('model')
    assert abs(prior[:,0].mean()-check.loc['follow','ndcg'])<1e-14
    group=meta.component.to_numpy()
    rows=[];overall=[]
    for k,s in result.items():
        v=observe(b,m,ok,s)
        np.testing.assert_allclose(v[:,0],m.per_query(s)[ok],atol=2e-15,rtol=0)
        np.testing.assert_array_equal(v[:,2:],prior[:,2:])
        overall.append(compare(k,before,v,group))
        rows.append(compare(k,prior,v,group))
    pd.DataFrame(overall).to_csv(out/'full.csv',index=False)
    t=pd.DataFrame(rows).rename(columns={'v183':'v201'})
    t.to_csv(out/'vs_v201.csv',index=False)
    print(t.to_string(index=False),flush=True)
