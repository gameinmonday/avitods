"""Measure V206 and V201 against the same cold D0-only continuous V183."""
from v206.interior import OUT,ROOT,ALL,NAMES,run,verify_sources,np,pd
from v200.evaluate import source,compare,observe


def main():
    verify_sources()
    folder=OUT.parent/'gap'
    folder.mkdir(exist_ok=True,parents=True)
    b,a,base,m,ok,meta=source('gap')
    group=meta.component.to_numpy()
    weight=meta.pooled_odds.clip(.2,5.).to_numpy()
    scores=run(b,a,base)
    values={k:observe(b,m,ok,s) for k,s in dict(v183=base,**scores).items()}
    for k,s in scores.items():
        np.testing.assert_allclose(values[k][:,0],m.per_query(s)[ok],rtol=0.,atol=2.e-15)
        np.testing.assert_array_equal(values[k][:,2:],values['v201'][:,2:])
    old=pd.DataFrame([compare(k,values['v183'],values[k],group) for k in ALL])
    anchor=pd.read_csv(ROOT/'results_v201/gap/full.csv',float_precision='round_trip').query("model=='follow'")
    np.testing.assert_allclose(old[old.model=='v201'].drop(columns='model'),anchor.drop(columns='model'),rtol=0,atol=1.e-14)
    old.to_csv(folder/'full.csv',index=False)
    direct=pd.DataFrame([compare(k,values['v201'],values[k],group,weight) for k in NAMES]).rename(columns={'v183':'v201'})
    direct.to_csv(folder/'vs_v201.csv',index=False)
    print(direct.to_string(index=False),flush=True)
    verify_sources()

if __name__=='__main__':main()
