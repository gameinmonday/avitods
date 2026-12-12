"""Use the V260 representation in a matched three-seed ensemble."""
from v260.fit import ROOT,Blocks,SEEDS,load,digest
from v250.base import report
from v233.base import np,pd,middle,zscore,PreparedNDCG
from v222.guard import vote
from v216.seed import raw,ORIGINAL

OUT=ROOT/'results_v261/attend'
NAMES=['separate','action','votes','value','all','local','increment','context','early','free','fixed']
SPEC=dict(anchor='V248 penalty',primary='votes',seeds=SEEDS,
    source={p:digest(ROOT/p) for p in ['v260/fit.py','v260/model.py','v222/guard.py','v250/base.py']},
    rule='Three V260 networks with a detached semantic branch, locally masked history while fitting '
         'and the same attention biases across runs. Majority vote by three training seeds at .04 '
         'within-query normalized score on positions 4-10, without a new coefficient search. '
         'Controls test either utility or ranking scores alone, utility votes, unanimity, first stage '
         'without word attention, residual effect of attention, votes supported by conditional contact '
         'probability, extension to ranks 2-10, unrestricted addition or a fixed sum with no seed votes.',
    gate='Previously used dates. Require both D3 and D4, at least three D3 parts, positive all, '
         'early, late, weighted and gap and inspect contact gain. Stress test the finalists.')


def forecast(d,day,h):
    return np.stack([load(d,'detached',seed,day,h) for seed in SEEDS]).astype(float)


def choose(b,s,x):
    def norms(k):
        return np.stack([.04*zscore(b,p[:,k]) for p in x])
    r=norms(0)
    a=norms(1)
    con=norms(2)
    loc=norms(3)
    mean=x.mean(0)
    from v246.directions import order
    return dict(separate=mean[:,0],action=mean[:,1],votes=vote(b,s,r,2),
                value=vote(b,s,a,2),all=vote(b,s,r,3),local=vote(b,s,loc,2),
                increment=vote(b,s,r-loc,2),context=vote(b,s,np.vstack([r,con]),5),
                early=order(b,s,dict(early=(r.mean(0),2,10)))['early'],
                free=s+r.mean(0),fixed=middle(b,s,r.mean(0)))


def run():
    data=Blocks('train')
    rows=[]
    def predict(b,a,s,gap):
        day=int(b.d.name)
        h=1 if gap else min(day,3)
        x=forecast(data,day,h)
        old=np.stack([raw(data,seed,day,h) for seed in ORIGINAL]).astype(float)
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        ok=m.ideal>0
        for k,name in enumerate(['rank','value','contact','local']):
            for seed,v,u in zip([*SEEDS,'mean'],[*x,x.mean(0)],[*old,old.mean(0)]):
                p=m.per_query(v[:,k])[ok]
                q=m.per_query(u)[ok]
                rows.append(dict(head=name,day='gap' if gap else day,seed=seed,n=len(p),
                         attention=p.mean(),v216=q.mean(),delta=(p-q).mean(),wins=int((p>q).sum()),losses=int((p<q).sum())))
        return choose(b,s,x)
    report('v261/attend.py',SPEC,OUT,NAMES,predict)
    pd.DataFrame(rows).to_csv(OUT/'diagnostic.csv',index=False)


if __name__=='__main__':
    run()
