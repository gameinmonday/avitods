"""Chronological placebo and strict support checks for target-specific history truncation."""
from v218.panel import OUT,REFS,np,pd
from v218.weights import Balance
from v218.metrics import rows,ess

def lag(f):
    return np.minimum(f.category_age.to_numpy(),f.item_age.to_numpy())

def windows(train,test):
    source=train[train.day>=3]
    q=source[source.eligible]
    records=[];diagnostics=[]
    counts=source.eligible.to_numpy()
    pooled=np.zeros(len(q))
    raw=np.zeros(len(q))
    for day,target in test.groupby('day'):
        hours=24*(int(day)-8)
        assert np.all(lag(target)>=hours)
        take=lag(source)>=hours
        f=source[take]
        w,info=Balance(f,target,True,True).solve(8)
        e=f.eligible.to_numpy()
        diagnostics.append(dict(day=day,lag_hours=hours,eligible_source=e.sum(),eligible_share=e.sum()/len(q),
                all_source_share=take.mean(),eligible_ess=ess(w[e]),test_displays=len(target),
                observed_min_lag=lag(target).min(),average_eligibility_proxy=np.average(e,weights=w),**info))
        for mode,weight in [('support_only',np.ones(len(f))),('support_matched',w)]:
            p=np.zeros(len(source))
            p[take]=weight*(len(target)/weight.sum())
            if mode=='support_matched':pooled+=p[counts]
            else:raw+=p[counts]
            rec,_=rows(f[f.eligible],weight[e],dict(period='late',target=day,method=mode))
            records.extend(rec)
    for mode,weight in [('support_only',raw),('support_matched',pooled)]:
        rec,_=rows(q,weight,dict(period='late',target='pooled',method=mode))
        records.extend(rec)
    t=pd.DataFrame(records)
    t.to_csv(OUT/'support.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'support_balance.csv',index=False)
    print(t.query("reference=='v201'")[['target','method','ess','delta','component_low','component_high','contacts']].round(6).to_string(index=False),flush=True)

def placebo(train):
    periods=[([0],1),([0,1],2),([0,1,2],3),([0,1,2],4)]
    results=[]
    for days,d in periods:
        source=train[train.day.isin(days)]
        target=train[train.day==d]
        w,info=Balance(source,target,False,True).solve(8)
        g=source[source.eligible]
        q=target[target.eligible]
        expected=w[source.eligible.to_numpy()]
        for k in REFS:
            x=(g.v209-g[k]).to_numpy()
            y=(q.v209-q[k]).to_numpy()
            actual=y.mean();raw=x.mean();balanced=np.average(x,weights=expected)
            results.append(dict(reference=k,train_end=days[-1],next_day=d,raw=raw,matched=balanced,observed=actual,
                   ess=ess(expected),eligible_target=len(q),matched_error=balanced-actual,raw_error=raw-actual,
                   improved=abs(balanced-actual)<abs(raw-actual),correct_sign=bool(balanced*actual>0),
                   max_residual_smd=info['max_abs_smd_after']))
    t=pd.DataFrame(results)
    t.to_csv(OUT/'placebo.csv',index=False)
    report=t.assign(mae_matched=t.matched_error.abs(),mae_raw=t.raw_error.abs()).groupby('reference')[['mae_matched','mae_raw','improved','correct_sign']].mean()
    print(report.round(6).to_string(),flush=True)
