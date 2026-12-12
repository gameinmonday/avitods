"""Measure day-conditional pCTR mapping with V216 as an otherwise identical control."""
from v253.fit import ROOT,load,SEEDS,Blocks,write,digest
from v216.seed import raw
from v233.base import middle,zscore,np,pd,PreparedNDCG
from v222.guard import vote
from v250.base import report

OUT=ROOT/'results_v254/stability'
NAMES=['raw','uniform','augment','natural','both','fixed','warped','random','contrast','agree','transfer','tail']
SPEC=dict(primary='random',anchor='V248 penalty',seeds=SEEDS,
    source={p:digest(ROOT/p) for p in ['v216/seed.py','v252/warp.py','v253/fit.py','v222/guard.py','v250/base.py']},
    rule='Use the first three V216 fits as raw controls. Keep the same splits, labels, optimizer, '
         'initialization and model class. Uniform transforms nine pCTR covariates in training and evaluation. '
         'Augment uses the same fixed transformation at 50 percent probability per training query. '
         'Natural is augmented training evaluated at original inputs. Both averages the two predictions. '
         'Random uses both with a two-of-three vote on .04 within-query standardized logits at places 4-10. '
         'Fixed and warped use original and uniform instead. Contrast ranks by the logit difference against '
         'unadjusted training. Agree requires all six adapted votes. Transfer uses uniform training at raw '
         'input scale. Tail uses the average adjusted logits without restricting ranks.',
    gate='D0, D1, D2 report exploration. Check D3, D4, D3 splits, cluster intervals, contacts, '
         'weighted, D0->4 and history losses versus V248, all reused periods.')


def scores(d,day,h):
    def stack(k):
        return np.stack([load(d,k,seed,day,h) for seed in SEEDS]).astype(float)
    ref=np.stack([raw(d,seed,day,h) for seed in SEEDS]).astype(float)
    u=stack('uniform')
    a=stack('augment')
    return dict(raw=ref,uniform=u[:,:,0],augment=a[:,:,0],natural=a[:,:,1],both=a.mean(2),transfer=u[:,:,1])


def choose(b,s,p):
    def z(x):
        return np.stack([.04*zscore(b,v) for v in x])
    w=z(p['uniform'])
    r=z(p['both'])
    f=z(p['raw'])
    top={k:x.mean(axis=0) for k,x in p.items()}
    top.update(fixed=vote(b,s,f,2),warped=vote(b,s,w,2),random=vote(b,s,r,2),
               contrast=middle(b,s,(r-f).mean(0)),agree=vote(b,s,np.concatenate([w,r]),6),tail=s+r.mean(0))
    return {k:top[k] for k in NAMES}


def run():
    data=Blocks('train')
    rows=[]
    def predict(b,a,s,gap):
        d=int(b.d.name)
        h=1 if gap else min(d,3)
        p=scores(data,d,h)
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        for k,values in p.items():
            for seed,v,base in zip([*SEEDS,'average'],[*values,values.mean(0)],[*p['raw'],p['raw'].mean(0)]):
                ok=m.ideal>0
                t=m.per_query(v)[ok]
                u=m.per_query(base)[ok]
                rows.append(dict(mode=k,day='gap' if gap else d,seed=seed,n=len(t),ndcg=t.mean(),
                                 delta=(t-u).mean(),wins=int((t>u).sum()),losses=int((t<u).sum())))
        return choose(b,s,p)
    report('v254/stability.py',SPEC,OUT,NAMES,predict)
    pd.DataFrame(rows).to_csv(OUT/'paired_seed.csv',index=False)


if __name__=='__main__':
    run()
