"""Sensitivity of V209's paired gain to unlabeled display distributions."""
from v218.panel import OUT,REFS,np,pd
from v218.weights import Balance
from v218.metrics import rows,firsts

def estimate(train,test):
    contrasts=[];leave=[];quality=[]
    firsts(train).to_csv(OUT/'first_positions.csv',index=False)
    for period,s in [('all',train),('late',train[train.day>=3])]:
        q=s[s.eligible]
        old=q.odds.clip(.2,5.).to_numpy()
        for name,w in [('unweighted',np.ones(len(q))),('prior_v11',old)]:
            v,e=rows(q,w,dict(period=period,target='pooled',method=name),include_omissions=name=='unweighted')
            contrasts.extend(v);leave.extend(e)
        specs=[('context',False,'matched',8),('matched',True,'matched',8),
               ('tight',True,'matched',3),('wide',True,'matched',20),
               ('raw_frequency',True,'raw',8),('without_frequency',True,'none',8)]
        for tag,T in [('pooled',test),*test.groupby('day')]:
            if tag!='pooled' and period=='all':continue
            for name,edits,mode,cap in specs:
                if tag!='pooled' and name!='matched':continue
                fit=Balance(s,T,period=='late',edits,mode)
                w,info=fit.solve(cap)
                meta=dict(period=period,target=tag,method=name)
                quality.append(dict(**meta,**info,cap=cap,eligibility_proxy=np.average(s.eligible,weights=w)))
                v,e=rows(q,w[s.eligible.to_numpy()],meta,include_omissions=name=='matched' and tag=='pooled')
                contrasts.extend(v);leave.extend(e)
    t=pd.DataFrame(contrasts)
    t.to_csv(OUT/'transport.csv',index=False)
    pd.DataFrame(quality).to_csv(OUT/'balance.csv',index=False)
    pd.DataFrame(leave).to_csv(OUT/'clusters.csv',index=False)
    u=t[t.reference=='v201'].copy()
    cols=['delta','contacts','component_low','low_envelope','stress_1pct']
    u[cols]*=1.e6
    print(u[['period','target','method','ess',*cols,'break_even']].round(5).to_string(index=False),flush=True)
