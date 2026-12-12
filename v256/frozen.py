"""Detach the teacher representation from ranking loss. Do gains transfer across seeds?"""
from v243.fit import SEEDS, Blocks, load
from v250.base import report
from v233.base import ROOT, np, pd, digest, middle, zscore, PreparedNDCG
from v222.guard import vote

OUT=ROOT/'results_v256/frozen'
NAMES=['ranking','action','detached','votes','value','all','student','level','odds','spread']
SPEC=dict(anchor='V248 penalty',primary='votes',seeds=SEEDS,
    source={p:digest(ROOT/p) for p in ['v243/fit.py','v243/model.py','v222/guard.py','v250/base.py']},
    finding='For the first seed in V245, detaching u from the ranking branch gave +.04103 standalone. '
            'The shared location and category embeddings still receive both gradients. '
            'Compare each matched seed and repeat all dates, including strict gap.',
    rule='Average log ranking scores across three fits. Try each of the ranking and implied action '
         'utility heads separately or use the same normalized .04 contribution as V244. The primary '
         'candidate needs at least two of three votes and a positive mean at places 4-10. Controls try '
         'unanimous votes, the implied action utility, the pCTR shock, predicted relative level, difference '
         'of action and ranking predictions or low dispersion. No new parameter search.',
    gate='D0-2, D3 (at least three folds), D4, weighted, contacts, D0->4 and history losses against V248. '
         'Previously used dates and selection on V245.')


def forecast(d,mode,day,h):
    return np.stack([load(d,seed,mode,day,h) for seed in SEEDS]).astype(float)


def choose(b,s,x):
    def norms(k):
        return np.stack([.04*zscore(b,p[:,k]) for p in x])
    r=norms(0)
    a=norms(1)
    mean=x.mean(0)
    mu=np.repeat(np.add.reduceat(mean[:,4],b.starts)/b.sizes,b.sizes)
    return dict(ranking=mean[:,0],action=mean[:,1],detached=middle(b,s,r.mean(0)),
                votes=vote(b,s,r,2),value=vote(b,s,a,2),all=vote(b,s,r,3),
                student=vote(b,s,norms(2),3),level=vote(b,s,norms(3),3),
                odds=vote(b,s,a-r,2),spread=vote(b,s,r*(mean[:,4]<mu),2))


def run():
    data=Blocks('train')
    rows=[]
    def predict(b,a,s,gap):
        day=int(b.d.name)
        h=1 if gap else min(day,3)
        x=forecast(data,'stop',day,h)
        old=forecast(data,'joint',day,h)
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        ok=m.ideal>0
        for k,name in enumerate(['rank','value','residual','estimate']):
            for seed,v,u in zip([*SEEDS,'mean'],[*x,x.mean(0)],[*old,old.mean(0)]):
                p=m.per_query(v[:,k])[ok]
                q=m.per_query(u[:,k])[ok]
                rows.append(dict(head=name,day='gap' if gap else day,seed=seed,n=len(p),
                         stop=p.mean(),joint=q.mean(),delta=(p-q).mean(),wins=int((p>q).sum()),losses=int((p<q).sum())))
        return choose(b,s,x)
    report('v256/frozen.py',SPEC,OUT,NAMES,predict)
    pd.DataFrame(rows).to_csv(OUT/'paired_seed.csv',index=False)


if __name__=='__main__':
    run()
