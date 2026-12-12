"""Paired changes from V201 with the V200 fixed history masks."""
import sys
from v205.coupled import OUT,PRIOR,NAMES,signals,candidates,codes,np,pd
from v200.evaluate import CUTS,sample,report,observe,PreparedNDCG,scenarios
def paired(key):
    orders=[]
    def factory(b,a,id,ix,small):
        nonlocal metric,block
        block=small
        metric=PreparedNDCG(small.d.group,small.d.item,b.d.y[ix])
        x=codes()[small.d.rows]
        effects={}
        for cut in CUTS:
            v=a[ix].copy()
            v[(v[:,8]>0)&(v[:,10]<cut),8]=0
            effects[cut]=signals(small,v,x)
        def predict(base,h):
            ref,res=candidates(small,base,effects[h])
            assert np.min(ref)>-32768
            orders.append(ref.astype(np.int16))
            return res
        return predict
    metric=None
    block=None
    raw,meta=sample(key,factory,OUT,NAMES)
    assert np.all(metric.ideal>0)
    eligible=np.ones(len(meta),bool)
    prior=np.stack([observe(block,metric,eligible,v) for v in orders])
    for k in NAMES:np.testing.assert_array_equal(raw[k][:,:,2:],prior[:,:,2:])
    tab,parts=scenarios(prior)
    saved=pd.read_csv(PRIOR.parent/f'checks/{key}.csv',dtype={'scenario':str}).query('model=="follow"').set_index('scenario')
    reps=pd.read_csv(PRIOR.parent/f'checks/{key}_masks.csv').query('model=="follow"').sort_values('rep')
    np.testing.assert_allclose(parts[:,:,0].mean(1),reps.ndcg,rtol=0,atol=2e-15)
    for k,v in tab.items():assert abs(v[:,0].mean()-saved.at[k,'ndcg'])<2e-14
    if key=='gap':
        ref=pd.read_csv(OUT.parent/'gap/vs_v201.csv').set_index('model')
        for k in NAMES:assert abs((raw[k][0,:,0]-prior[0,:,0]).mean()-ref.at[k,'delta'])<1e-14
    else:
        expected=pd.read_csv(PRIOR/'per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[meta.index]
        np.testing.assert_allclose(prior[0,:,0],expected.follow,rtol=0,atol=2e-15)
    raw['v183']=prior
    return raw,meta
def evaluate(keys):
    dest=OUT.parent/'checks'
    dest.mkdir(exist_ok=True,parents=True)
    draws={};ids={}
    def emit(tag,subset):
        res,rep=report(draws,ids,NAMES,subset)
        t=pd.DataFrame(res).rename(columns={'v183':'v201'})
        v=pd.DataFrame(rep).rename(columns={'v183':'v201'})
        t.to_csv(dest/f'{tag}.csv',index=False)
        v.to_csv(dest/f'{tag}_masks.csv',index=False)
        print(tag,t[t.scenario=='test_mix'].to_string(index=False),v.assign(win=v.delta>0).groupby('model').win.sum().to_dict(),flush=True)
    for key in keys:
        draws[key],ids[key]=paired(key)
        emit(key,[key])
    if 'd3' in keys and 'd4' in keys:emit('late',['d3','d4'])
if __name__=='__main__':evaluate(sys.argv[1:] or ['gap','d3','d4'])
