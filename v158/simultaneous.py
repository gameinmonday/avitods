"""Cluster Gaussian multiplier bands over all pairs among V109–V156 on the same searches."""
import json
import numpy as np
import pandas as pd
from v156.compare import ROWS,ROOT
from v21.compare import load
OUT=ROOT/'results_v158/selection'
REPEATS=20000
SEED=158031
def matrix():
    h=ROOT/'results_v109/combined/per_query.csv.gz'
    base=pd.read_csv(h,float_precision='round_trip').set_index('query_index')
    info=pd.read_csv(ROOT/'results_v21/audit/clusters.csv.gz',usecols=['day','query_index','component']).set_index('query_index').loc[base.index]
    assert len(base)==31292 and base.index.is_unique
    np.testing.assert_array_equal(info.day,base.day)
    grouped={}
    for v,k,label in ROWS:
        if v<109 or v>156:continue
        path,name=k.rsplit('/',1)
        grouped.setdefault((v,path),[]).append((name,label))
    codes=['99/1','V3'];labels=['99% V3 и 1% V6','V3']
    values=[base[k].to_numpy() for k in ['blend99','v3']]
    for (v,path),fields in grouped.items():
        f=pd.read_csv(ROOT/f'results_v{v}/{path}/per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[base.index]
        np.testing.assert_array_equal(info.day,f.day)
        for name,label in fields:
            score=f[name].to_numpy()
            assert len(score)==len(base) and np.isfinite(score).all()
            assert abs(load(v,path+'/'+name)['all']['candidate']-score.mean())<2e-10,(v,path,name)
            codes.append(f'V{v}/{path}/{name}');labels.append(label);values.append(score)
    assert len(codes)==len(set(codes))
    return info,np.column_stack(values),codes,labels

def analyze(info,y,codes,labels,period):
    clusters=pd.factorize(pd.MultiIndex.from_frame(info[['day','component']]),sort=False)[0]
    n,k=y.shape;m=1+clusters.max()
    means=y.mean(0)
    # Every candidate is measured on the same slates. Remove the common baseline first for stability.
    diffs=y-y[:,[0]]
    a=np.zeros((m,k))
    np.add.at(a,clusters,diffs-diffs.mean(0))
    cov=a.T@a*(m/(m-1))/(n*n)
    u,v=np.triu_indices(k,1)
    var=np.diag(cov)
    sigma=np.sqrt(np.maximum(0,var[u]+var[v]-2*cov[u,v]))
    use=sigma>1e-10
    u,v,sigma=u[use],v[use],sigma[use]
    eig,rotation=np.linalg.eigh(cov)
    keep=eig>eig.max()*1.e-13
    root=rotation[:,keep]*np.sqrt(eig[keep])
    assert np.allclose(root@root.T,cov,atol=1e-17,rtol=1e-9)
    rng=np.random.default_rng(SEED)
    stats=[]
    for start in range(0,REPEATS,200):
        noise=rng.standard_normal((min(200,REPEATS-start),keep.sum()))@root.T
        # One maximum for all pairs, including the possibility of picking both endpoints post hoc.
        stats.append(np.max(np.abs(noise[:,u]-noise[:,v])/sigma,axis=1))
    maximum=np.concatenate(stats)
    critical=float(np.quantile(maximum,.95,method='higher'))
    rows=[]
    for ref in ['99/1','V3','V109/combined/veto','V142/combined/purpose','V146/calibration/separate','V150/combination/both']:
        j=codes.index(ref)
        for i,name in enumerate(codes):
            if i==j:continue
            se=np.sqrt(max(0.,cov[i,i]+cov[j,j]-2*cov[i,j]))
            if se<1e-10:se=0.
            d=means[i]-means[j]
            p=(1+np.count_nonzero(maximum>=abs(d)/se))/(1+REPEATS) if se else 1.
            rows.append(dict(period=period,candidate=name,reference=ref,ndcg=means[i],delta=d,stderror=se,
                 pointwise_low=d-1.96*se,pointwise_high=d+1.96*se,joint_low=d-critical*se,joint_high=d+critical*se,adjusted_p=p))
    print(period,n,m,k,len(u),critical,flush=True)
    return pd.DataFrame(rows),dict(n=n,clusters=int(m),columns=k,pairs=int(len(u)),critical=critical)
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    info,y,codes,labels=matrix()
    table=[];meta={}
    for period,mask in [('all',info.day>=0),('late',info.day>=3)]:
        t,meta[period]=analyze(info[mask],y[mask],codes,labels,period)
        table.append(t)
    f=pd.concat(table,ignore_index=True)
    f.to_csv(OUT/'bands.csv',index=False)
    pd.DataFrame(dict(code=codes,label=labels)).to_csv(OUT/'models.csv',index=False)
    meta.update(seed=SEED,replicates=REPEATS,scope='Pointwise by time window, simultaneous across every distinct pair from V109 through V156 plus V3 and 99/1. Gaussian cluster multiplier with common weights for all models. Fixed formulas, same historical slates. Does not account for attempts outside this family, adaptive development or future drift.')
    (OUT/'design.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(f.query("period=='all' and candidate in ['V150/combination/both','V156/reprice/reduce']").to_string(index=False))
if __name__=='__main__':main()
