"""Cluster-conditional intervals and decision sensitivity on fixed, paired slates."""
from v218.panel import np,pd,REFS
from scipy.stats import t as student

def ess(w):
    return float(w.sum()**2/(w@w)) if w.sum() else 0.

def ids(q):
    # Keep recurring phrases and the same V209 winner together even across dates.
    keys=dict(component=pd.MultiIndex.from_frame(q[['day','component']]),phrase=q.phrase,
              category=q.category,leader=q.anchor,day=q.day)
    return {k:pd.factorize(v,sort=False)[0] for k,v in keys.items()}

def group_stats(x,w,g):
    N=w.sum()
    mass=np.bincount(g,weights=w)
    effect=np.bincount(g,weights=w*x)
    use=mass>0
    mass,effect=mass[use],effect[use]
    n=len(mass)
    mu=np.sum(x*w)/N
    z=effect-mu*mass
    effective=ess(mass)
    se=np.sqrt(n/(n-1)*(z@z))/N if n>1 else np.nan
    # Guard for heavily unbalanced groups. A descriptive sensitivity interval,
    # with effective count in the critical value only, not a simultaneous CI.
    radius=se*student.ppf(.975,max(1.,effective-1.)) if n>1 else np.nan
    leave=(np.sum(x*w)-effect)/(N-mass) if n>1 else np.full(n,np.nan)
    return dict(groups=n,effective_groups=effective,active=int((np.abs(effect)>1.e-14).sum()),
            low=mu-radius,high=mu+radius,leave_min=leave.min(),leave_max=leave.max(),
            positive_omissions=int((leave>0).sum()),largest_gain=effect.max()/N,largest_loss=effect.min()/N)

def rows(q,weights,meta,include_omissions=False):
    w=weights/weights.sum()
    clusters=ids(q)
    records=[];omissions=[]
    for ref in REFS:
        first=q[ref+'_first'].to_numpy()
        d=(q.v209-q[ref]).to_numpy()
        dc=(q.v209_contacts-q[ref+'_contacts']).to_numpy()
        risk=q[ref+'_risk'].to_numpy()
        den=w@risk
        mu=w@d
        assert np.min(risk+d)>-1.e-14
        r=dict(**meta,reference=ref,n=len(q),ess=ess(w),ndcg=w@q.v209,baseline=w@q[ref],
             delta=mu,opens=w@(d-dc),contacts=w@dc,
             wins=int(np.sum(d>1.e-14)),losses=int(np.sum(d< -1.e-14)),
             weighted_win_share=w@(d>1.e-14),weighted_loss_share=w@(d< -1.e-14),
             affected=w@(risk>1.e-14),changed_first=w@first,changed_first_delta=w@(first*d),
             changed_first_contacts=w@(first*dc),other_delta=w@((~first)*d),
             top1_better=w@(q.v209_top>q[ref+'_top']),top1_worse=w@(q.v209_top<q[ref+'_top']),
             worst_mean_loss=den,contact_ess=ess(w[q.n_contacts>0]),
             break_even=mu/(mu+den) if mu>0 else 0.,stress_1pct=.99*mu-.01*den,
             stress_2pct=.98*mu-.02*den,
             stress_leaders_10pct=mu-.10*w@(first*(risk+d)))
        for kind,g in clusters.items():
            a=group_stats(d,w,g)
            r[kind+'_low']=a['low'];r[kind+'_high']=a['high']
            if include_omissions:
                for subset,value in [('ndcg',a),('contacts',group_stats(dc,w,g))]:
                    omissions.append(dict(**meta,reference=ref,outcome=subset,cluster=kind,
                        delta=mu if subset=='ndcg' else w@dc,**value))
            if kind=='component':
                h=group_stats(dc,w,g)
                r.update(contacts_low=h['low'],contacts_high=h['high'],component_ess=a['effective_groups'])
        # The envelope checks each clustering separately; it is not a joint confidence claim.
        r['low_envelope']=min(r[k+'_low'] for k in ('component','phrase','category','leader'))
        r['high_envelope']=max(r[k+'_high'] for k in ('component','phrase','category','leader'))
        records.append(r)
    return records,omissions

def firsts(train):
    rec=[]
    for period,u in [('all',train),('late',train[train.day>=3]),*train.groupby('day')]:
        for ref in REFS:
            f=u[u[ref+'_first']]
            q=f[f.eligible]
            x=q.v209_top.to_numpy();y=q[ref+'_top'].to_numpy()
            n=len(q)
            up=x>y;down=x<y
            active=up|down
            fields=dict(period=period,reference=ref,eligible_total=int(u.eligible.sum()),all_changed=len(f),
                       eligible_changed=n,better=int(up.sum()),worse=int(down.sum()),tied=int((x==y).sum()),
                       more_active=int(np.sum((x>0)&(y==0))),less_active=int(np.sum((x==0)&(y>0))),
                       more_contacts=int(np.sum((x==3)&(y!=3))),less_contacts=int(np.sum((x!=3)&(y==3))),
                       new_action_rate=np.mean(x>0),old_action_rate=np.mean(y>0),
                       new_contact_rate=np.mean(x==3),old_contact_rate=np.mean(y==3),
                       mean_weight_change=np.mean(x-y),p_improved=np.mean(up),p_worse=np.mean(down),
                       p_improved_among_discordant=np.mean(up[active]) if active.sum()>=10 else np.nan,
                       changed_slate_contribution=(q.v209-q[ref]).sum()/u.eligible.sum())
            sub=q.loc[active]
            if len(sub):
                codes=ids(sub)
                fields['discordant_components']=int(codes['component'].max()+1)
                fields['discordant_phrases']=int(codes['phrase'].max()+1)
                if min(fields['discordant_components'],fields['discordant_phrases'])>=10:
                    for k in ['component','phrase']:
                        res=group_stats(up[active].astype(float),np.ones(len(sub)),codes[k])
                        fields[k+'_low']=max(0.,res['low'])
                        fields[k+'_high']=min(1.,res['high'])
            rec.append(fields)
    return pd.DataFrame(rec)
