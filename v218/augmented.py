"""Cross-fitted augmentation of the display-level importance-weighted contrasts."""
from scipy import sparse
from v218.panel import OUT,REFS,np,pd
from v218.metrics import ids,group_stats,ess
from v218.weights import Balance
from v218.dependence import connected

FOLDS=5
SEED=21819
PENALTY=200.

def fit(A,B,Y,folds,use,dest_use):
    # One regression per output. Restrict gains to displays where the two
    # rankings differ. Ridge smoothing suppresses rare-feature coefficients.
    source=np.zeros_like(Y)
    target=np.zeros((B.shape[0],Y.shape[1]))
    for k in range(FOLDS):
        tr=use&(folds!=k)
        va=use&(folds==k)
        x=A[tr]
        gram=(x.T@x).toarray()
        gram.flat[::gram.shape[1]+1]+=PENALTY
        gram[0,0]-=PENALTY
        beta=np.linalg.solve(gram,x.T@Y[tr])
        source[va]=A[va]@beta
        target+=B@beta*np.mean(folds==k)
    target[~dest_use]=0.
    return source,target


def contrast(source,target,library,tag):
    wfit=Balance(source,target,library,True)
    w,_=wfit.solve(8)
    A=sparse.hstack([np.ones((len(source),1)),wfit.X],format='csr')
    B=sparse.hstack([np.ones((len(target),1)),wfit.destination],format='csr')
    eligible=source.eligible.to_numpy()
    # Day/component labels are only published for evaluated slates. Observed
    # phrases and winners group all slates, including zero-action examples.
    keys={k:pd.factorize(source[k])[0] for k in ('phrase','anchor')}
    ids_eligible=ids(source[eligible])['component']
    component=np.arange(len(source))+int(ids_eligible.max())+1
    component[eligible]=ids_eligible
    group=connected([*keys.values(),component])
    perm=np.random.default_rng(SEED).permutation(group.max()+1)
    folds=perm[group]%FOLDS
    assert np.unique(folds).size==FOLDS
    one=np.ones(len(source),bool)
    all_target=np.ones(len(target),bool)
    E,H=fit(A,B,eligible[:,None].astype(float),folds,one,all_target)
    E=np.clip(E[:,0],0.,1.);H=np.clip(H[:,0],0.,1.)
    norm=H.mean()+w@(eligible-E)/len(source)
    assert 0<norm<1
    weights=w/w.sum()
    records=[]
    for ref in REFS:
        y=np.column_stack([source.v209-source[ref],source.v209_contacts-source[ref+'_contacts']])
        u,v=fit(A,B,y,folds,source[ref+'_risk'].to_numpy()>1.e-14,target[ref+'_risk'].to_numpy()>1.e-14)
        assert np.all(y[~eligible]==0)
        expected=v.mean(0)
        score=expected+w@(y-u)/len(source)
        adjusted=score/norm
        for k,name in enumerate(['ndcg','contact']):
            direct=(weights@y[:,k])/(weights@eligible)
            model=expected[k]/H.mean()
            q=adjusted[k]
            residual=(y[:,k]-u[:,k]-q*(eligible-E))/norm
            h=group_stats(residual*w,np.ones(len(source)),group)
            rec=dict(period=tag,reference=ref,outcome=name,source=len(source),target=len(target),groups=int(group.max()+1),
                min_fold_share=np.bincount(folds).min()/len(source),max_fold_share=np.bincount(folds).max()/len(source),
                weighted_eligibility=weights@eligible,regression_eligibility=H.mean(),augmented_eligibility=norm,
                weighted=direct,regression_only=model,augmented=q,
                low_fixed_nuisance=q+h['low']-np.mean(residual*w),high_fixed_nuisance=q+h['high']-np.mean(residual*w))
            if 'eligible' in target:
                if name=='ndcg':actual=(target.v209-target[ref]).sum()/target.eligible.sum()
                else:actual=(target.v209_contacts-target[ref+'_contacts']).sum()/target.eligible.sum()
                rec.update(observed=actual,weighted_error=direct-actual,augmented_error=q-actual)
            records.append(rec)
    return records

def main(train,test):
    rows=[]
    for label,s in [('all',train),('late',train[train.day>=3])]:
        rows.extend(contrast(s,test,label=='late',label))
    for day in [1,2,3,4]:
        rows.extend(contrast(train[train.day<min(day,3)],train[train.day==day],False,f'placebo_{day}'))
    t=pd.DataFrame(rows)
    t.to_csv(OUT/'augmented.csv',index=False)
    print(t.query("reference=='v201' and outcome=='ndcg'")[['period','weighted_eligibility','augmented_eligibility','weighted','augmented','regression_only','observed']].round(6).to_string(index=False),flush=True)
