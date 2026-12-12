"""Sensitivity of the fixed gain to simultaneous group perturbations and family mixture."""
from scipy.optimize import brentq
from v227.panel import OUT,REFS,np,pd
from v227.robust import clusters
from v227.transfer import Calibration
from v218.dependence import stress as pigeonhole,REPEATS
SEED=227629

def limits(mass,gain,multiplier):
    """Extrema of a mixture ratio when largest factor / smallest factor <= multiplier."""
    assert np.all(mass>0)
    order=np.argsort(gain/mass)
    y=gain[order]
    x=mass[order]
    # At either optimum, masses on one side of the optimum mean take one extreme
    # value and those on the other side take the other. Scan all such partitions.
    a,b=np.r_[0.,x.cumsum()],np.r_[0.,y.cumsum()]
    down=(y.sum()+(multiplier-1)*b)/(x.sum()+(multiplier-1)*a)
    up=(multiplier*y.sum()-(multiplier-1)*b)/(multiplier*x.sum()-(multiplier-1)*a)
    return down.min(),up.max()

def movement(f,w,key):
    active=f.exposed.to_numpy()
    a=w[active].sum()
    control=~active
    names=f.loc[active,key].astype(str)
    count=names.value_counts()
    # Pool undersized groups on exposure counts alone. Category values stay private.
    labels=names.where(names.map(count)>=80,'pooled')
    codes=pd.factorize(labels)[0]
    mass=np.bincount(codes,weights=w[active])
    rows=[]
    for ref in REFS:
        delta=(f.v225-f[ref]).to_numpy()
        gains=np.bincount(codes,weights=w[active]*delta[active])
        background=w[control]@delta[control]
        def scope(g):
            lower,upper=limits(mass,gains,g)
            return background+a*lower,background+a*upper
        lo2,hi2=scope(2.)
        lo4,hi4=scope(4.)
        base=scope(1.)[0]
        np.testing.assert_allclose(base,w@delta,rtol=0.,atol=1.e-14)
        threshold=brentq(lambda g:scope(g)[0],1.,100.) if base>0 and scope(100.)[0]<0 else np.nan
        rows.append(dict(reference=ref,partition=key,groups=len(mass),minimum_group_n=int(np.bincount(codes).min()),
                         active_share=a,delta=base,min_2x=lo2,max_2x=hi2,min_4x=lo4,max_4x=hi4,
                         ratio_to_zero_within_100=threshold,positive_at_100x=scope(100.)[0]>0))
    return rows

def report(train,test):
    draws=[];composition=[]
    for j,(period,s) in enumerate([('all',train),('late',train[train.day>=3])]):
        f=s[s.eligible]
        g=clusters(f)
        groups=[g[k] for k in ['category','phrase','component']]
        X=np.column_stack([(f.v225-f[k]).to_numpy() for k in REFS])
        adjusted,_=Calibration(s,test,True).solve(8)
        for label,weights in [('unweighted',np.ones(len(f))),('matched',adjusted[s.eligible.to_numpy()])]:
            w=weights/weights.sum()
            d=pigeonhole(groups,w,X,SEED+j)
            info=dict(period=period,method=label)
            for i,k in enumerate(REFS):
                lo,med,hi=np.quantile(d[:,i],[.025,.50,.975])
                draws.append(dict(**info,reference=k,draws=REPEATS,seed=SEED+j,delta=w@X[:,i],
                    p025=lo,p50=med,p975=hi,positive_runs=int((d[:,i]>0).sum())))
            for key in ['query_family','title_family','brand_incidence','category']:
                composition.extend({**info,**row} for row in movement(f,w,key))
    d=pd.DataFrame(draws)
    c=pd.DataFrame(composition)
    d.to_csv(OUT/'crossed.csv',index=False)
    c.to_csv(OUT/'family_stress.csv',index=False)
    print(d.query("reference=='v222'").round(6).to_string(index=False),flush=True)
    print(c.query("reference=='v222' and method=='unweighted'")[['period','partition','groups','min_2x','min_4x','ratio_to_zero_within_100']].round(6).to_string(index=False),flush=True)
