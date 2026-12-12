"""Disentangle changing rank one from changes elsewhere in the same display."""
from v218.panel import OUT,REFS,np,pd,read,D,group_starts
from v218.metrics import ess,group_stats,ids
from v218.weights import Balance


def add_idcg(train):
    y=read('train','y')
    starts=group_starts(read('train','g'))
    day=read('train','day')[starts]
    # The in-memory panel is concatenated by day and then by its original position.
    order=np.argsort(day,kind='stable')
    np.testing.assert_array_equal(day[order],train.day)
    n=np.add.reduceat(y>0,starts)[order]
    c=np.add.reduceat(y==3,starts)[order]
    np.testing.assert_array_equal(n>0,train.eligible)
    np.testing.assert_array_equal(c,train.n_contacts)
    disc=np.r_[0.,D.cumsum()]
    return disc[np.minimum(10,n)]+2.*disc[np.minimum(10,c)]

def detail(f,w,period,mode):
    eligible=f.eligible.to_numpy()
    den=w[eligible].sum()
    ideal=np.maximum(f.ideal.to_numpy(),1.)
    out=[]
    g=ids(f[eligible])
    for ref in REFS:
        first=f[ref+'_first'].to_numpy()
        if not first.any():continue
        y=f.v209_top.to_numpy();r=f[ref+'_top'].to_numpy()
        assert np.all(y[~first]==r[~first])
        prefix=(D[0]-D[1])*(y-r)/ideal
        contact=(D[0]-D[1])*3.*((y==3).astype(float)-(r==3))/ideal
        overall=(f.v209-f[ref]).to_numpy()
        active=first&eligible
        def prob(x):return np.average(x[first],weights=w[first])
        def effect(x):return w@x/den
        def interval(x):return group_stats(x[eligible],w[eligible],g['component'])
        residual=overall-prefix
        assert np.max(np.abs(overall[~eligible]))<1.e-14
        a=interval(prefix)
        b=interval(residual)
        out.append(dict(period=period,method=mode,reference=ref,eligible=int(eligible.sum()),eligible_ess=ess(w[eligible]),
               all_changed=int(first.sum()),changed_ess=ess(w[first]),eligible_changed=int(active.sum()),changed_eligible_ess=ess(w[active]),
               p_new_action_all_changes=prob(y>0),p_old_action_all_changes=prob(r>0),
               p_new_contact_all_changes=prob(y==3),p_old_contact_all_changes=prob(r==3),
               p_better_all_changes=prob(y>r),p_worse_all_changes=prob(y<r),p_tied_all_changes=prob(y==r),
               delta=effect(overall),slates_with_new_leader=effect(first*overall),slates_with_same_leader=effect((~first)*overall),
               first_boundary=effect(prefix),first_contacts=effect(contact),first_low=a['low'],first_high=a['high'],
               remaining=effect(residual),remaining_low=b['low'],remaining_high=b['high']))
    return out

def main(train,test):
    f=train.copy()
    f['ideal']=add_idcg(f)
    rows=[]
    for p,s in [('all',f),('late',f[f.day>=3]),*f.groupby('day')]:
        rows.extend(detail(s,np.ones(len(s)),p,'unweighted'))
        if p in ['all','late']:
            w,_=Balance(s,test,p=='late',True).solve(8)
            rows.extend(detail(s,w,p,'matched'))
    data=pd.DataFrame(rows)
    data.to_csv(OUT/'leader.csv',index=False)
    print(data.query("reference=='v201'")[['period','method','all_changed','eligible_changed','changed_eligible_ess','delta','first_boundary','remaining','slates_with_same_leader']].round(6).to_string(index=False),flush=True)
