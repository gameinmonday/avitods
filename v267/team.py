"""Combine the detached price and click-rate teacher with day-normalized attention."""
from v263.stack import ROOT,np,pd,report,digest,versus,Blocks,vote,zscore,protect,net,forecasts,verify,run_once
from v263.stack import OUT as TRIAL
from v261.attend import forecast,OUT as TEACHER

OUT=ROOT/'results_v267/team'
NAMES=['teacher','open','joint','strict','pooled','casual','both','residual']
SPEC=dict(anchor='V248 penalty',primary='teacher',
    source={p:digest(ROOT/p) for p in ['v260/fit.py','v260/model.py','v263/stack.py','v258/stack.py',
                                      'v222/guard.py','v261/attend.py','v250/base.py']},
    rule='Use V258 top-three review first, then three V260 ranking heads with V263 contact veto '
         'on the resulting 4-10 permutation. Test omitting the veto, requiring four or five of six '
         'with V254, voting on the average of each pair of seed predictions, four of six with no '
         'contact veto, applying both ensembles in succession or using the difference between families. '
         'Same strength .04 throughout. No weight search.',
    gate='Assess V248, V261 and V263 increments, D0–2, D3 (at least three folds), D4, all and '
         'late with and without weights, D0->4 and contact gains. Reused validation dates.')


def teaching(b,d,day,h):
    p=forecast(d,day,h)
    return np.stack([.04*zscore(b,x) for x in p[:,:,0]])


def combine(b,entry,x,y,prob):
    def safe(candidate):
        return protect(b,entry,candidate,prob,1)
    open_order=vote(b,entry,y,2)
    full=np.vstack([x,y])
    main=vote(b,entry,full,4)
    first=safe(vote(b,entry,x,2))
    next_step=vote(b,first,y,2)
    return dict(teacher=safe(open_order),open=open_order,joint=safe(main),
                strict=safe(vote(b,entry,full,5)),pooled=safe(vote(b,entry,.5*(x+y),2)),
                casual=main,both=protect(b,first,next_step,prob,1),residual=safe(vote(b,entry,y-x,2)))


def run():
    data=Blocks('train')
    def predict(b,a,s,gap):
        day=int(b.d.name)
        h=1 if gap else min(day,3)
        _,choices,*_=run_once(b,a,s,gap)
        entry=choices['review']
        x=net(b,data,day,h)
        y=teaching(b,data,day,h)
        prob=forecasts(b,gap)
        if not gap:
            verify(b,protect(b,entry,vote(b,entry,x,2),prob,1),TRIAL,'allow')
            verify(b,vote(b,s,y,2),TEACHER,'votes')
        return combine(b,entry,x,y,prob)
    report('v267/team.py',SPEC,OUT,NAMES,predict)
    versus(OUT,NAMES,TRIAL,'allow','v263')
    versus(OUT,NAMES,TEACHER,'votes','v261')


if __name__=='__main__':
    run()
