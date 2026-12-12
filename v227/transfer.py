"""Balance pre-show histories and the storage-rule opportunity without test predictions."""
from scipy import sparse
from v218.weights import Balance
from v227.panel import OUT,ROOT,REFS,np,pd
from v227.robust import REMOVE,review,records,ess

class Calibration(Balance):
    def __init__(self,source,test,full):
        n=len(source)
        f=pd.concat([source,test],ignore_index=True)
        features=dict(category=f.category,exposed=f.exposed,brand=f.brand_incidence,kind=f.title_family,
               amount=np.searchsorted([0,1,3,7],f.bonus_count),fraction=np.searchsorted([0.,.05,.15,.3],f.bonus_fraction),
               graphics=f.exposed&f.Graphics,ps=f.exposed&f.PlayStation,phones=f.exposed&f.smartphone_either,
               component=f.exposed&f.components,console=f.exposed&f.consoles,
               apple=f.exposed&f.apple_either)
        if full:
            features.update(age=np.where(np.isfinite(f.age),np.searchsorted([24.,48.,72.,96.],f.age,side='right'),5),
                 size=np.searchsorted([9,15,30,50,80],f['size']),known=f.known,seen=f.seen,
                 views=np.searchsorted([0.,5.,30.,100.,300.,1000.],f.views),
                 pctr=np.searchsorted([.05,.10,.2,.4],f.pctr))
        cols=[];keys=[];sparse_test=0.
        for key,v in features.items():
            a=np.asarray(v)
            for cell in np.unique(a):
                values=a==cell
                if values[:n].sum()<80:
                    sparse_test+=values[n:].mean()
                    continue
                if (~values[:n]).sum()<80:continue
                cols.append(values);keys.append(key)
        if full:
            cols.append(f.phrase_visibility.to_numpy());keys.append('phrase_visibility')
        self.sparse_test=sparse_test
        X=sparse.csr_matrix(np.stack(cols,axis=1),dtype=float)
        self.X=X[:n];self.keys=np.array(keys)
        self.mean=np.asarray(self.X.mean(0)).ravel()
        self.sd=np.maximum(np.sqrt(np.maximum(np.asarray(self.X.power(2).mean(0)).ravel()-self.mean**2,0)),.10)
        self.target=np.asarray(X[n:].mean(0)).ravel()
        self.n=n

def decompose(f,w,period,mode):
    w=w/w.sum()
    out=[]
    stages={'v222_minus_v209':f.v222-f.v209,'v225_minus_v209':f.v225-f.v209,
            'v225_minus_v222':f.v225-f.v222,'inside_minus_v222':f.inside-f.v222,'v225_minus_inside':f.v225-f.inside}
    for key,v in stages.items():
        d=v.to_numpy();active=abs(d)>1.e-14
        best=np.argsort(-w*d)
        i=best[:3];j=best[:1]
        def omit(index):return (w@d-w[index]@d[index])/(1.-w[index].sum())
        out.append(dict(period=period,method=mode,stage=key,n=len(w),delta=w@d,
             active=int(active.sum()),effective_changes=ess(w[active]),positive=int((d>1.e-14).sum()),
             negative=int((d< -1.e-14).sum()),without_best=omit(j),without_top_three=omit(i),
             exposed=w@(d*f.exposed),graphics=w@(d*f.Graphics),components=w@(d*f.components),
             consoles=w@(d*f.consoles),contact_slates=w@(d*(f.n_contacts>0)),
             outside_components_and_consoles=w@(d*(~f.both_sectors))))
    return out

def report(train,test):
    rows=[];drops=[];omissions=[];diagnostics=[];decomp=[]
    for period,s in [('all',train),('late',train[train.day>=3]),('early',train[train.day<3]),*train.groupby('day')]:
        f=s[s.eligible]
        options={'unweighted':np.ones(len(f)),'prior_v11':f.pooled_odds.clip(.2,5.).to_numpy()}
        if period in ['all','late']:
            for name,full,cap in [('family',False,8),('matched',True,8),('tight',True,3),('wide',True,20)]:
                w,detail=Calibration(s,test,full).solve(cap)
                diagnostics.append(dict(period=period,method=name,cap=cap,**detail,
                                matched_exposure=np.average(s.exposed,weights=w),observed_exposure=test.exposed.mean(),
                                matched_graphics=np.average(s.Graphics&s.exposed,weights=w),
                                observed_graphics=(test.Graphics&test.exposed).mean()))
                options[name]=w[s.eligible.to_numpy()]
        for mode,w in options.items():
            v,d=review(f,w,period,mode)
            rows.extend(v)
            decomp.extend(decompose(f,w,period,mode))
            if period in ['all','late','early'] and mode in ['unweighted','matched','family']:
                omissions.extend(d)
                drops.extend(records(f,w,period,mode,REMOVE))
    for filename,data in [('contrasts',rows),('omissions',omissions),('exclusions',drops),('balance',diagnostics),('stages',decomp)]:
        pd.DataFrame(data).to_csv(OUT/(filename+'.csv'),index=False)
    t=pd.DataFrame(rows)
    print(t.query("reference=='v222' and period in ('all','late')")[['period','method','delta','component_low','component_high','phrase_low','all_links_low','changed_ess']].round(6).to_string(index=False),flush=True)

def coverage(train,test):
    rows=[]
    for label,table in [('train',train),('test',test)]:
        windows=[('all',table),*table.groupby('day')]
        if label=='train':windows.extend([('early',table[table.day<3]),('late',table[table.day>=3])])
        for period,s in windows:
            active=s.exposed
            stats=dict(part=label,period=period,n=len(s),activated=int(active.sum()),rate=active.mean(),bonus_rows=int(s.bonus_count.sum()))
            for k in ['components','consoles','both_sectors','Graphics','PlayStation','phone_either','apple_either','smartphone_either']:
                stats[k+'_share']=(active&s[k]).mean()
                stats[k+'_among_active']=s.loc[active,k].mean()
            rows.append(stats)
    pd.DataFrame(rows).to_csv(OUT/'coverage.csv',index=False)
