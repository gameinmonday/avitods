"""Re-estimate V3 and the incremental value of the last rules under artificial profile aging."""
from v221.stale import CACHE,OUT,SCENARIOS
from v213.measure import baseline,dataset,PreparedNDCG,WORDS,shifts,continuous,signals,codes,changes,apply,original,observe,compare,np,pd,json,digest
from v204.rules import offsets
REPORT=OUT.parent/'checks'

def data(b,a,key):
    if key=='raw':return a,baseline(1,4)
    receipt=json.loads((OUT/f'{key}.json').read_text())
    path=CACHE/f'{key}.npy'
    history=CACHE/f'{key}_x.npy'
    assert receipt['scores']==digest(path) and receipt['profile']==digest(history)
    x=a.copy()
    x[:,6:15]=np.load(history)
    return x,np.load(path).astype(float)

def price(b,x):
    # pandas cannot factorize a completely empty MultiIndex on the no-history
    # intervention. No historical median is observed and no rule can fire.
    if not np.any(x[:,9]>=2):return np.zeros(len(x))
    return changes(b,x)['combined']

def measure(keys):
    b,a,_=dataset(4)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    assert ok.sum()==6397
    meta=original().set_index('query_index').loc[m.group_ids[ok]]
    g=meta.component.to_numpy()
    w=meta.pooled_odds.clip(.2,5.).to_numpy()
    words=np.load(WORDS/'signatures_train.npy',mmap_mode='r')[b.d.rows,0]
    c=codes()[b.d.rows]
    obs={};tests=[];summaries=[]
    def record(key,name,ref,reference):
        tests.append(dict(scenario=key,ref_scenario=ref,ref_model=reference,**compare(name,obs[ref][reference],obs[key][name],g,w)))
    for key in ['raw',*keys]:
        x,p=data(b,a,key)
        duplicate=p+shifts(b,x,words)['expensive']
        sequence=continuous(b,duplicate,signals(b,x,c))
        more=apply(b,sequence,offsets(b,x,True)['directed'],price(b,x))
        raw=dict(v3=p,duplicate=duplicate,sequence=sequence,**{k:more[k] for k in ('catalog','budget','joint')})
        obs[key]={k:observe(b,m,ok,v) for k,v in raw.items()}
        for k,r in raw.items():
            np.testing.assert_allclose(obs[key][k][:,0],m.per_query(r)[ok],atol=2.e-15,rtol=0.)
            if k in ('catalog','budget','joint'):
                np.testing.assert_array_equal(obs[key][k][:,2:],obs[key]['sequence'][:,2:])
        if key=='raw':
            assert abs(m.mean(p)-.305061)<1e-6
        for k,r in [('joint','v3'),('sequence','duplicate'),('joint','sequence'),('catalog','sequence'),('budget','sequence')]:
            record(key,k,key,r)
        if key!='raw':
            for k in raw:record(key,k,'raw',k)
        if key=='adapted':
            for k in raw:record(key,k,'aged',k)
        summaries.append(dict(scenario=key,n=int(ok.sum()),**{k:v[:,0].mean() for k,v in obs[key].items()}))
    t=pd.DataFrame(summaries)
    print(t.round(7).to_string(index=False),flush=True)
    if keys==SCENARIOS:
        REPORT.mkdir(exist_ok=True,parents=True)
        t.to_csv(REPORT/'summary.csv',index=False)
        pd.DataFrame(tests).rename(columns={'v183':'baseline'}).to_csv(REPORT/'paired.csv',index=False)
if __name__=='__main__':measure(SCENARIOS)
