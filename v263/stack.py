"""Combine review of price promotions and a day-normalized attention ensemble."""
from v258.stack import run_once,OUT as ENTRY,forecasts
from v254.stability import OUT as NETWORK,SEEDS,load,Blocks
from v250.base import ROOT,np,pd,report,digest,versus
from v233.base import verify,zscore
from v222.guard import vote

OUT=ROOT/'results_v263/stack'
NAMES=['joint','unanimous','direct','reviewed','allow']
SPEC=dict(anchor='V248 penalty',primary='joint',seeds=SEEDS,
    source={p:digest(ROOT/p) for p in ['v258/stack.py','v258/rule.py','v253/fit.py','v254/stability.py',
                                       'v222/guard.py','v250/base.py']},
    rule='First apply V258 review to positions 2-3, then V254 random votes on places 4-10 '
         'from the same three seeds at the original strength. Controls require unanimity, '
         'apply the review only for the final model, or also ask the V6 heads to veto moves '
         'within ranks 4-10 that lower the discounted contact probability. No tuning of weights.',
    gate='Positive D0-2, D3 incl. three folds, D4, late and overall, weighted, full gap, '
         'contact contribution and stress versus V248. Show V254/V258 incremental effects separately. '
         'Selected on reused validation days.')


def net(b,d,day,h):
    p=np.stack([load(d,'augment',seed,day,h) for seed in SEEDS]).astype(float)
    return np.stack([.04*zscore(b,x) for x in p.mean(2)])


def protect(b,prior,candidate,prob,passes):
    old=np.lexsort((b.d.item,-prior,b.d.group))
    new=np.lexsort((b.d.item,-candidate,b.d.group))
    rank=np.arange(len(prior))-np.repeat(b.starts,b.sizes)
    dk=(rank<10)/np.log2(2.+rank)
    change=(prob[:,new,2].astype(float)-prob[:,old,2].astype(float))*dk
    ok=(np.add.reduceat(change,b.starts,axis=1)>=-1.e-15).sum(0)>=passes
    return np.where(np.repeat(ok,b.sizes),candidate,prior)


def combine(b,base,entry,x,prob):
    joint=vote(b,entry,x,2)
    raw=vote(b,base,x,2)
    return dict(joint=joint,unanimous=vote(b,entry,x,3),direct=protect(b,base,raw,prob,2),
                reviewed=protect(b,entry,joint,prob,2),allow=protect(b,entry,joint,prob,1))


def run():
    data=Blocks('train')
    def predict(b,a,s,gap):
        day=int(b.d.name)
        h=1 if gap else min(day,3)
        _,choices,*_=run_once(b,a,s,gap)
        entry=choices['review']
        x=net(b,data,day,h)
        if not gap:
            verify(b,entry,ENTRY,'review')
            verify(b,vote(b,s,x,2),NETWORK,'random')
        return combine(b,s,entry,x,forecasts(b,gap))
    report('v263/stack.py',SPEC,OUT,NAMES,predict)
    versus(OUT,NAMES,NETWORK,'random','v254')
    versus(OUT,NAMES,ENTRY,'review','v258')


if __name__=='__main__':
    run()
