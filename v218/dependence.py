"""Conservative dependence checks. Never treat repeated displays as independent wins."""
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from v218.panel import OUT,REFS,np,pd
from v218.metrics import ids,group_stats,ess
from v218.weights import Balance
REPEATS=2048
SEED=2189321

def connected(keys):
    # A transitive union: two appearances in the same component, normalized
    # phrase, or winner-item cluster cannot belong to distinct holdout groups.
    n=len(keys[0])
    x=np.arange(n)
    pairs=[]
    for k in keys:
        first=np.full(int(k.max())+1,n)
        np.minimum.at(first,k,x)
        pairs.append(first[k])
    mat=coo_matrix((np.ones(n*len(pairs)),(np.tile(x,len(pairs)),np.concatenate(pairs))),shape=(n,n))
    return connected_components(mat,directed=False)[1]

def stress(groups,weights,values,seed):
    # Bayesian pigeonhole sensitivity. Independent Exp(1) factors per category,
    # normalized phrase and component, then normalize at the query level. This
    # deliberately inflates uncertainty where the grouping structures overlap.
    rng=np.random.default_rng(seed)
    results=[]
    for start in range(0,REPEATS,32):
        factors=np.ones((32,len(weights)))
        for key in groups:
            factors*=rng.exponential(size=(32,int(key.max())+1))[:,key]
        factors*=weights
        factors/=factors.sum(1,keepdims=True)
        results.append(factors@values)
    return np.concatenate(results)

def main(train,test):
    report=[];extremes=[]
    for idx,(period,s) in enumerate([('all',train),('late',train[train.day>=3])]):
        q=s[s.eligible]
        m,_=Balance(s,test,period=='late',True).solve(8)
        group=ids(q)
        union={name:connected([group[k] for k in columns]) for name,columns in [
            ('phrase_component',['component','phrase']),('phrase_component_leader',['component','phrase','leader'])]}
        for mode,w in [('unweighted',np.ones(len(q))),('matched',m[s.eligible.to_numpy()])]:
            signals={}
            for ref in REFS:
                signals[ref,'ndcg']=(q.v209-q[ref]).to_numpy()
                signals[ref,'contacts']=(q.v209_contacts-q[ref+'_contacts']).to_numpy()
            draws=stress([group[k] for k in ['category','phrase','component']],w,np.column_stack(list(signals.values())),SEED+idx)
            for i,((ref,metric),x) in enumerate(signals.items()):
                meta=dict(period=period,reference=ref,metric=metric,mode=mode,n=len(q),delta=np.average(x,weights=w))
                lo,med,hi=np.quantile(draws[:,i],[.025,.5,.975])
                report.append(dict(**meta,draws=REPEATS,seed=SEED+idx,p025=lo,p50=med,p975=hi,positive_runs=int((draws[:,i]>0).sum())))
                for label,g in union.items():
                    sizes=np.bincount(g,weights=w)/w.sum()
                    result=group_stats(x,w,g)
                    result['heaviest_mass']=sizes.max()
                    extremes.append(dict(**meta,cluster=label,**result))
    t=pd.DataFrame(report)
    t.to_csv(OUT/'crossed.csv',index=False)
    u=pd.DataFrame(extremes)
    u.to_csv(OUT/'linked.csv',index=False)
    print(t.query("reference=='v201' and metric=='ndcg'").round(6).to_string(index=False),flush=True)
    print(u.query("reference=='v201' and metric=='ndcg' and cluster=='phrase_component_leader'")[['period','mode','groups','effective_groups','heaviest_mass','leave_min','low','high']].round(6).to_string(index=False),flush=True)
