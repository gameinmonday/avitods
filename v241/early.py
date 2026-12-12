"""Count early V240 blocks and net gains in bins of forecast contact risk."""
import numpy as np
import pandas as pd
from v240.build import ROOT,read
from v240.rules import changes
from v241.blocks import proposals,risk,apply
from v233.base import current,dataset,PreparedNDCG
from v237.diagnose import forecasts
OUT=ROOT/'results_v241/early'

def one(day):
    assert day in (0,1,2)
    b,a,z=dataset(day)
    s=current(b,a,z)
    plan=proposals(b,s,changes(a,read(str(day)))['demand'])
    hp=forecasts(b)
    scores=risk(plan,hp)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    y=b.d.y[plan.ix]
    index=plan.groups[plan.labels]
    valid=m.ideal[plan.groups]>0
    count=(m.ideal>0).sum()
    delta=y*plan.weights/np.maximum(m.ideal[index],1)
    def total(x):return np.add.reduceat(x,plan.begin)
    value=total(delta)
    action=total(np.where(y==3,delta,0.))
    base=m.per_query(s)
    target=m.per_query(plan.proposal)
    observed=np.bincount(plan.groups,weights=value,minlength=len(base))
    np.testing.assert_allclose((target-base)[m.ideal>0],observed[m.ideal>0],atol=2.e-15)
    ref=pd.read_csv(ROOT/'results_v240/order/per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    np.testing.assert_array_equal(target[m.ideal>0],ref.loc[m.group_ids[m.ideal>0],'demand'])
    rows=[]
    for kind,ratios in scores.items():
        low=ratios.min(0)
        med=np.median(ratios,axis=0)
        for key,reject in dict(baseline=low<0,unanimous=low>1,majority=med>1,
                               double=low>2,twice_med=med>2,half=low>1.5).items():
            pred=apply(plan,reject)
            actual=m.per_query(pred)
            net=np.where(reject,0.,value)
            vals=np.bincount(plan.groups,weights=net,minlength=len(base))
            np.testing.assert_allclose((actual-base)[m.ideal>0],vals[m.ideal>0],atol=2.e-15)
            contact=np.where(reject,0.,action)
            rows.append(dict(day=day,kind=kind,key=key,n=count,blocks=len(net),veto=reject.sum(),
                             retained=valid.sum()-(valid&reject).sum(),delta=net.sum(),direct=contact.sum(),var=vals@vals,
                             moved_contacts=(abs(contact)>1.e-14).sum(),denied_contacts=((abs(action)>1.e-14)&reject).sum(),
                             wins=(vals>1.e-14).sum(),losses=(vals< -1.e-14).sum()))
    print('day',day,'blocks',plan.n,flush=True)
    return rows

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    t=pd.DataFrame([row for d in range(3) for row in one(d)])
    t.to_csv(OUT/'daily.csv',index=False)
    g=t.groupby(['kind','key']).sum()
    g['veto_share']=g.veto/g.blocks
    g['se']=np.sqrt(g['var'])/g.n
    g['contact']=g.direct/g.n
    g['gain']=g.delta/g.n
    g=g.join(t.assign(date_delta=t.delta/t.n).pivot(index=['kind','key'],columns='day',values='date_delta'))
    g.to_csv(OUT/'summary.csv')
    cols=['gain','se','contact',0,1,2]
    g[cols]*=1.e6
    print(g[cols+['veto_share','moved_contacts','denied_contacts']].sort_values('gain',ascending=False).round(3).to_string())
