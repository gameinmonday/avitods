"""Interior choices robust to reweighting the small number of mixed-action slates."""
from v193.protect import values,history,fit,inputs,USE,DAYS,current,against,trial,ROOT,np,pd,write,digest,dataset,heads,forecasts,check
import json
OUT=ROOT/'results_v193/consensus'
NAMES=['stable','unanimity','paired']
REPS=128
SEED=193007
SPEC=dict(primary=NAMES[0],anchor='V183 expensive',schedule={str(k):list(v) for k,v in DAYS.items()},test_days=[0,1,2,3,4],
    sources={p:digest(ROOT/p) for p in ['v192/pairs.py','v192/choice.py','v193/protect.py','v191/value.py','v186/context.py','v70/consensus.py','v85/verify.py']},
    motivation='The V193 interior score increases on D2 through D4, but drops on D1. With one day of training there are only 189 mixed-action slates for 29 coefficients, so a few high leverage observations can affect the decision. Measure fit stability when the weight of each training query changes while retaining every pair in that query jointly. D1 and all other days have been inspected.',
    bootstrap=dict(seed=SEED,replicates=REPS,weights='Independent Exp(1) weights per query, common to all its pairs; normalize within dates to preserve the effective number of slates per date. Refit V192 each time.'),
    rule='Keep the V193 interior and action guard. Require the 10th percentile fitted log odds in favor of the challenger minus the original full-data posterior SD to exceed log(1.25). Select the best pair on this conservative margin. Controls require simultaneous action and contact support by all three V6 seeds, or a positive normalized gain change by V85.',
    gate='Positive D0-2, D3 (at least three of five parts), D4, late, all, weighted late and all and direct contact gain and transfer. Dates extensively reused.')
def robust(records):
    model=fit(records)
    rng=np.random.default_rng(SEED)
    by_day=[np.unique(g,return_inverse=True)[1] for x,g,w in records]
    models=[]
    for _ in range(REPS):
        perturbed=[]
        for (x,g,w),inv in zip(records,by_day):
            r=rng.exponential(size=int(inv.max())+1)[inv]
            v=w*r
            v*=w.sum()/v.sum()
            perturbed.append((x,g,v))
        models.append(fit(perturbed)['coef'])
    model['replicates']=models
    return model
def methods(b,a,base,inp,model,probs,v85):
    if model is None:return {k:np.zeros_like(base) for k in NAMES}
    offset,act=inp
    order=np.lexsort((b.d.item,-base,b.d.group))
    position=np.arange(len(order))-np.repeat(b.starts,b.sizes)
    tied=(base[order[1:]]==base[order[:-1]])&(position[1:]>0)
    any_tie=np.r_[False,tied]|np.r_[tied,False]
    k=np.flatnonzero((position[1:]>=2)&(position[1:]<10)&~any_tie[1:]&~any_tie[:-1])
    left=order[k];right=order[k+1]
    near=(base[left]-base[right]<=.08)&(act[right]>=act[left])
    left=left[near];right=right[near];rank=position[k[near]+1]
    d=(values(b,a,right,base,offset)-values(b,a,left,base,offset))[:,USE]
    draws=d@np.asarray(model['replicates']).T
    mean=np.quantile(draws,.10,axis=1)
    sd=np.sqrt(np.sum((d@np.asarray(model['cov']))*d,axis=1).clip(min=0))
    margin=mean-sd
    accept=margin>=np.log(1.25)
    disc=1/np.log2(rank+1)-1/np.log2(rank+2)
    importance=disc*np.minimum(act[left],act[right])*margin
    def select(mask):
        i=np.flatnonzero(mask)
        group=b.d.group[left[i]]
        order=np.lexsort((left[i],-importance[i],group))
        keep=i[order[np.unique(group[order],return_index=True)[1]]]
        out=np.zeros_like(base)
        gap=base[left[keep]]-base[right[keep]]
        out[left[keep]]=-gap;out[right[keep]]=gap
        return out
    diff=probs[:,right,1:].astype(float)-probs[:,left,1:].astype(float)
    unanimous=((diff.sum(2)>=0)&(diff[:,:,1]>=0)).all(axis=0)
    gain=v85.astype(float).prod(1)
    return dict(stable=select(accept),unanimity=select(accept&unanimous),paired=select(accept&(gain[right]>=gain[left])))
class Backtest:
    def __init__(self):self.records={};self.model={}
    def __call__(self,b,a,z):
        day=int(b.d.name);base=current(b,a,z)[0]
        inp=inputs(b)
        prev=DAYS[day]
        if prev not in self.model:self.model[prev]=robust([self.records[d] for d in prev]) if prev else None
        model=self.model[prev]
        effect=methods(b,a,base,inp,model,heads(b),forecasts(b) if model else None)
        coverage={k:check(b,base,v) for k,v in effect.items()}
        write(OUT/f'coverage_{day}.json',dict(coverage=coverage,train_days=list(prev),observations=model and model['n'],events=model and model['pairs']))
        if day<3:self.records[day]=history(b,a,base,inp[0])
        return {k:base+d for k,d in effect.items()}
def gap():
    from v191.gap import replay,report
    b,a,z=dataset(0)
    model=robust([history(b,a,current(b,a,z)[0],inputs(b)[0])])
    b,a,prior=replay()
    preds=np.stack([np.load(f'/tmp/gap98/gap_networks/{i}.npy') for i in [20262,67031,67049]])
    n85=np.load('/tmp/gap98/gap_networks/85.npy')
    d=methods(b,a,prior,inputs(b,True),model,preds,n85)
    for value in d.values():check(b,prior,value)
    report(b,prior,d,ROOT/'results_v193/consensus_gap')
if __name__=='__main__':
    trial('v193/consensus.py',SPEC,OUT,Backtest(),NAMES)
    against(OUT,NAMES)
    gap()
