"""Aggregate coverage and prespecified broad differences. No raw phrases or identifiers exported."""
from v218.panel import OUT,REFS,np,pd
from v218.metrics import ids,ess
from scipy.stats import t as student

def coverage(train,test):
    rows=[]
    for label,f in [('train',train),('test',test)]:
        periods=[('pooled',f),*f.groupby('day')]
        if label=='train':periods.append(('late',f[f.day>=3]))
        for tag,u in periods:
            lib=label=='test' or u.day.min()>=3
            info=dict(source=label,period=tag,displays=len(u),eligible=int(u.eligible.sum()) if label=='train' else np.nan,
                     category_age_median_including_missing=u.category_age.median(),
                     known_category_age_median=u.category_age[np.isfinite(u.category_age)].median(),
                     min_known_category_lag=u.category_age.min(),item_lag_missing=int(u.item_lag_missing.sum()),
                     seen_item=u.seen.mean(),category_known=u.category_known.mean(),category_recent=(u.category_age<24).mean(),
                     no_category_or_item_view_in_96h=((u.category_age>=96)&(u.item_age>=96)).mean(),
                     mean_item_repeat=u.return_rate.mean(),phrase_repeat=(u.phrase_count>1).mean(),
                     leader_repeat=u.leader_repeat.mean(),standardized_item_repeat=u.visible_share.mean(),
                     standardized_phrase_repeat=u.visible_phrase.mean(),standardized_leader_repeat=u.visible_leader.mean(),
                     fraction_catalog_known=u.seen_share.mean() if lib else np.nan,
                     fraction_phrase_known=u.seen_phrase.mean() if lib else np.nan,
                     fraction_leader_known=u.seen_leader.mean() if lib else np.nan)
            for ref in REFS:
                r=u[ref+'_risk']
                rows.append(dict(**info,reference=ref,changed_first=int(u[ref+'_first'].sum()),changed_first_share=u[ref+'_first'].mean(),
                       changed_set=int(u[ref+'_set'].sum()),changed_order=int((r>1.e-14).sum()),changed_share=(r>1.e-14).mean(),
                       positions_per_slate=u[ref+'_positions'].mean(),max_loss_per_display=r.mean()))
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'coverage.csv',index=False)


def classes(f,leaders,lib):
    lab=f.category.map({cat:f'volume_{j+1}' for j,cat in enumerate(leaders)}).fillna('pooled_smaller')
    out=dict(category=lab.to_numpy(),history=np.select([~np.isfinite(f.category_age),f.category_age<24,
              f.category_age<72,f.category_age<96],['none','recent','24_to_72','72_to_96'],'96_plus'),
              viewed_offer=np.where(f.seen,'viewed','no_view'),mixed=np.where(f.mixed,'mixed','one_profile'),
              item_age=np.select([f.fresh==0.,f.fresh<=.2],['none_new','up_to_fifth'],'over_fifth'))
    if lib:
        out.update(phrase_library=np.where(f.seen_phrase,'known','new'),
                  catalog_library=np.select([f.seen_share==0.,f.seen_share<.25],['none','below_quarter'],'at_least_quarter'),
                  leader_library=np.where(f.seen_leader,'known','new'),
                  novelty=np.select([f.seen_phrase&(f.seen_share==0.),f.seen_phrase, f.seen_share==0.],
                                     ['old_phrase_no_offer','old_phrase_some_offer','new_phrase_no_offer'],'new_phrase_some_offer'))
    return out


def uncertainty(d,group):
    g=group
    n=int(g.max()+1)
    count=np.bincount(g)
    raw=np.bincount(g,weights=d)
    neff=ess(count.astype(float))
    se=np.sqrt(n/(n-1))*np.linalg.norm(raw-d.mean()*count)/len(d) if n>=2 else np.inf
    return se,neff,int((np.abs(raw)>1.e-14).sum())

def aggregate(train,test):
    # Category volume ranking uses all unlabeled training impressions. Output only size-ordered buckets.
    leaders=train.category.value_counts().index[:8]
    rows=[]
    for period,u in [('all',train),('late',train[train.day>=3])]:
        eligible=u.eligible.to_numpy()
        G=classes(u,leaders,period=='late')
        T=classes(test,leaders,period=='late')
        for lab,code in G.items():
            for value in np.unique(code):
                member=code==value
                f=u[member&eligible]
                if len(f)<100:continue
                clusters=ids(f)
                for k in REFS:
                    d=(f.v209-f[k]).to_numpy()
                    contacts=(f.v209_contacts-f[k+'_contacts']).to_numpy()
                    sc,effc,ac=uncertainty(d,clusters['component'])
                    sp,effp,ap=uncertainty(d,clusters['phrase'])
                    n_eff=min(effc,effp)
                    support=min(ac,ap)
                    reliable=(n_eff>=20 and support>=20 and len(f)>=200)
                    x=dict(period=period,reference=k,variable=lab,bucket=value,
                        source_share=member.mean(),test_share=(T[lab]==value).mean(),eligible_count=len(f),
                        active_components=ac,active_phrases=ap,minimum_effective_groups=n_eff,
                        enough_for_interval=reliable,delta=d.mean(),contribution=d.sum()/eligible.sum(),contacts=contacts.mean(),
                        up=int((d>1.e-14).sum()),down=int((d< -1.e-14).sum()),se=max(sc,sp))
                    rows.append(x)
    t=pd.DataFrame(rows)
    # A family covers *all* displayed segments, baselines and evaluation windows.
    z=student.ppf(1.-.025/len(t),np.maximum(1.,t.minimum_effective_groups-1.))
    b=t.enough_for_interval
    t.loc[b,'low_family']=(t.delta-z*t.se)[b]
    t.loc[b,'high_family']=(t.delta+z*t.se)[b]
    t.to_csv(OUT/'segments.csv',index=False)
    print(t.query("reference=='v201' and period=='late'")[['variable','bucket','eligible_count','delta','contribution','contacts']].round(6).to_string(index=False),flush=True)
