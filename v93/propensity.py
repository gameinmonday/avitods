"""Select price-pool rerankers by out-of-sample predicted contact propensity."""
from v91.selection import against,compare,pd,write,np,ROOT,json,details,digest,group_starts
from v70.consensus import heads
from v15.metric_boundary import Boundary
OUT=ROOT/'results_v93/propensity'
NAMES=['propensity','full','auxiliary']
SPEC={'primary':'propensity',
 'motivation':'V89 and V90 perform better on the small contact stratum. Estimate contact potential from the three frozen V67 networks before observing any actions.',
 'rule':'For each query take the mean network probability for every outcome and compute probability of at least one contact divided by probability of at least one action assuming conditional independence between rows. If >=0.05, choose V89 half blend; otherwise V81. This is a complete-query switch, so selecting between cached per-query metrics is exact. Same chronological forecasts as V67.',
 'controls':'Select V89 full replacement, or V90 half blend at the same fixed threshold.',
 'gate':'Positive early, D3 >=3 folds, D4 and total and late weighted and unweighted vs V81. Contact case counts are only part of the evaluation.'}
def routing(d):
    b=Boundary(d,labels=False)
    p=heads(b).mean(0).astype(float)
    def any_event(prob):
        return -np.expm1(np.add.reduceat(np.log1p(-np.minimum(prob,1.-1e-12)),b.starts))
    rate=any_event(p[:,2])/np.maximum(1.e-12,any_event(p[:,1]+p[:,2]))
    assert np.all((rate>=0)&(rate<=1)) and np.all(np.isfinite(rate))
    return pd.DataFrame(dict(query_index=b.d.group[b.starts],risk=rate,route=rate>=.05))
def main():
    meta=dict(SPEC,sha256=digest(ROOT/'v93/propensity.py'))
    if (OUT/'choice.json').is_file():assert json.loads((OUT/'choice.json').read_text())==meta
    write(OUT/'choice.json',meta)
    test=routing('test')
    src=pd.concat([routing(i) for i in range(5)],ignore_index=True)
    a,b=[pd.read_csv(ROOT/file/'per_query.csv.gz',float_precision='round_trip').set_index('query_index') for file in ['results_v89/peer','results_v90/utility']]
    assert a.index.is_unique and len(a)==31292
    np.testing.assert_array_equal(a.v81,b.loc[a.index,'v81'])
    flag=src.set_index('query_index').loc[a.index,'route']
    out=a.drop(columns=['original_net','price_net','peer','ballot','replace'])
    for k,s in zip(NAMES,[a.peer,a['replace'],b.loc[a.index,'peer']]):
        out[k]=np.where(flag,s,a.v81)
        write(OUT/f'{k}.json',details(out.rename(columns={k:'candidate'})))
    write(OUT/'coverage.json',dict(total_test=len(test),selected_test=int(test.route.sum()),total_train=len(src),selected_train=int(src.route.sum()),selected_eligible=int(flag.sum()),
                                  contact_rate_selected=float((a.n_contacts[flag]>0).mean()),contact_rate_rest=float((a.n_contacts[~flag]>0).mean())))
    out.to_csv(OUT/'per_query.csv.gz',float_format='%.17g')
    compare(OUT,NAMES)
    against(OUT,NAMES)
if __name__=='__main__':main()
