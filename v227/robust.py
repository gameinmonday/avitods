"""Fixed gain decompositions, transitive family links and leave-out comparisons."""
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import t as student
from v227.panel import OUT,ROOT,REFS,np,pd
from v218.metrics import ess,group_stats
from v218.dependence import connected

def linked(train,edges):
    q,item=edges
    code=pd.factorize(item)[0]
    root=np.full(int(code.max())+1,len(train))
    np.minimum.at(root,code,q)
    graph=coo_matrix((np.ones(len(q)),(q,root[code])),shape=(len(train),len(train)))
    cluster=connected_components(graph,directed=False)[1]
    result=train.copy()
    result['links']=cluster
    return result

def clusters(f):
    g=dict(day=f.day,component=pd.MultiIndex.from_frame(f[['day','component']]),phrase=f.phrase,category=f.category,
           same_discounted_item=f.links,query_family=f.query_family,title_family=f.title_family)
    blocks={k:pd.factorize(v,sort=False)[0] for k,v in g.items()}
    blocks['all_links']=connected([blocks[k] for k in ['component','phrase','same_discounted_item']])
    return blocks

def review(f,w,period,mode,omissions=True):
    w=w/w.sum()
    ids=clusters(f)
    summary=[];deletion=[]
    for ref in REFS:
        d=(f.v225-f[ref]).to_numpy()
        info=dict(period=period,method=mode,reference=ref,n=len(f),ess=ess(w),ndcg=w@f.v225,baseline=w@f[ref],
                  delta=w@d,wins=int((d>1.e-14).sum()),losses=int((d< -1.e-14).sum()),
                  active=int((abs(d)>1.e-14).sum()),exposure_ess=ess(w[f.exposed]),
                  changed_ess=ess(w[abs(d)>1.e-14]),contribution_when_exposed=w@(f.exposed*d),
                  contribution_when_unexposed=w@((~f.exposed)*d),contact_slate_contribution=w@((f.n_contacts>0)*d))
        for key,g in ids.items():
            tests=group_stats(d,w,g)
            if key in ['component','phrase','category','all_links','same_discounted_item']:
                info[key+'_low']=tests['low']
                info[key+'_high']=tests['high']
            if omissions:
                gain=np.bincount(g,weights=w*d)
                size=np.bincount(g,weights=w)
                best=np.argsort(gain)[::-1]
                cumulative=np.cumsum(gain[best])
                erased=np.flatnonzero(cumulative>=gain.sum()-1.e-14)
                two=best[:2]
                drop2=(gain.sum()-gain[two].sum())/(1.-size[two].sum()) if len(best)>2 else np.nan
                deletion.append(dict(period=period,method=mode,reference=ref,cluster=key,n=len(f),delta=w@d,
                          heaviest_mass=size.max(),min_winners_to_erase=(int(erased[0]+1) if gain.sum()>1.e-14 else 0),
                          after_two_largest_gains=drop2,**tests))
        summary.append(info)
    return summary,deletion

def records(f,w,period,mode,mask_key):
    # The complement can include many unaffected slates. Report both contribution and
    # conditional change, preserving the original denominator for the first number.
    w=w/w.sum()
    result=[]
    bonus=(f.v225-f.v222).to_numpy()
    base=(f.v222-f.v209).to_numpy()
    inside=(f.inside-f.v222).to_numpy()
    change=(f.v225-f.inside).to_numpy()
    assert np.max(np.abs(inside+change-bonus))<1.e-14
    for name in mask_key:
        drop=f[name].to_numpy(dtype=bool)
        keep=~drop
        c=pd.factorize(pd.MultiIndex.from_frame(f.loc[keep,['day','component']]))[0]
        g=pd.factorize(f.phrase[keep])[0]
        interval=group_stats(bonus[keep],w[keep],c)
        exact=group_stats(bonus[keep],w[keep],g)
        result.append(dict(period=period,method=mode,removed=name,n=len(f),dropped=int(drop.sum()),
                dropped_exposed=int((drop&f.exposed).sum()),dropped_changed=int((drop&(abs(bonus)>1.e-14)).sum()),
                dropped_mass=w@drop,contribution=w@(drop*bonus),residual_contribution=w@(keep*bonus),
                remaining_v222=float(np.average(bonus[keep],weights=w[keep])),component_low=interval['low'],
                component_high=interval['high'],phrase_low=exact['low'],phrase_high=exact['high'],
                remaining_v209=float(np.average((base+bonus)[keep],weights=w[keep])),
                remaining_blend99=float(np.average((f.v225-f.blend99).to_numpy()[keep],weights=w[keep])),
                remaining_positive=int(np.sum(keep&(bonus>1.e-14))),remaining_negative=int(np.sum(keep&(bonus< -1.e-14))),
                remaining_inside=float(np.average(inside[keep],weights=w[keep])),
                remaining_membership=float(np.average(change[keep],weights=w[keep]))))
    return result

REMOVE=['components','consoles','both_sectors','Graphics','RAM','Storage','PlayStation','Xbox','Switch','Tablets',
        'phone_query','phone_titles','phone_either','apple_either','smartphone_either','main_category']

def family(train,test):
    rows=[]
    for tag,s in [('all',train),('late',train[train.day>=3])]:
        for col in ['query_family','title_family','brand_incidence']:
            for key,part in s.groupby(col):
                f=part[part.eligible]
                if len(f)<40:continue
                g=pd.factorize(pd.MultiIndex.from_frame(f[['day','component']]))[0]
                h=pd.factorize(f.phrase)[0]
                d=(f.v225-f.v222).to_numpy()
                a=group_stats(d,np.ones(len(f)),g)
                b=group_stats(d,np.ones(len(f)),h)
                valid=len(f)>=100 and min(a['effective_groups'],b['effective_groups'],a['active'],b['active'])>=15
                rows.append(dict(period=tag,group=col,family=key,total_displays=len(part),source_share=len(part)/len(s),
                         test_share=(test[col]==key).mean(),test_affected=int(((test[col]==key)&test.exposed).sum()),
                         eligible=len(f),exposed=int(f.exposed.sum()),wins=int((d>1.e-14).sum()),losses=int((d< -1.e-14).sum()),
                         contribution=d.sum()/s.eligible.sum(),delta=d.mean(),inside_contribution=(f.inside-f.v222).sum()/s.eligible.sum(),
                         membership_contribution=(f.v225-f.inside).sum()/s.eligible.sum(),reliable_interval=valid,
                         lower=min(a['low'],b['low']) if valid else np.nan,upper=max(a['high'],b['high']) if valid else np.nan))
    pd.DataFrame(rows).to_csv(OUT/'families.csv',index=False)

def actions():
    def get(path,name):
        return pd.read_csv(ROOT/f'results_v{path}/actions.csv',float_precision='round_trip').query('name==@name').set_index('day')
    a=get('225/stack','memory')
    rows=[]
    for ref,b in [('v222',get('222/vote','six')),('v209',get('209/combined','joint')),('inside',get('225/stack','inside'))]:
        for period,days in [('all',list(range(5))),('late',[3,4]),*[(str(j),[j]) for j in range(5)]]:
            x=a.loc[days];y=b.loc[days]
            np.testing.assert_array_equal(x.n,y.n)
            n=x.n.sum()
            op=(x.weighted_opens-y.weighted_opens).sum()/n
            c=(x.weighted_contacts-y.weighted_contacts).sum()/n
            rows.append(dict(reference=ref,period=period,n=n,open_delta=op,contact_delta=c,delta=op+c,
                    open_slots=(x.open_slots-y.open_slots).sum(),contact_slots=(x.contact_slots-y.contact_slots).sum()))
    pd.DataFrame(rows).to_csv(OUT/'actions.csv',index=False)
