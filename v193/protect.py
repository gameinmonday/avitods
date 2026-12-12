"""Restrict contact-choice exchanges to neighboring interior slots and require action support."""
from v192.choice import values,history,fit,inputs,USE,DAYS,current,against,trial,ROOT,np,pd,write,digest,dataset,heads
from v85.verify import forecasts
OUT=ROOT/'results_v193/interior'
NAMES=['inside','unanimous','normalized']
SPEC=dict(primary=NAMES[0],anchor='V183 expensive',schedule={str(k):list(v) for k,v in DAYS.items()},test_days=[0,1,2,3,4],
    sources={p:digest(ROOT/p) for p in ['v192/pairs.py','v192/choice.py','v192/positions.py','v191/value.py','v186/context.py','v70/consensus.py','v85/verify.py']},
    motivation='The V192 guard had total losses of 1.262 and 1.970 raw normalized points among swaps at #1 and #10 and less than 0.30 loss for any other position. In the day-0-only transfer these two positions contributed most of its benefit. These findings use all evaluation days. Assess a new rule without the two jumps.',
    rule='Use the V192 conditional-choice model and eligibility criteria of its open_guard among ranks 2 through 10 only. Independently re-select the highest-priority pair from this interior, preserving the leader and all top-ten members. Controls require action and contact support by all three V6 seeds, or a positive V85 expected normalized gain change. Direct contribution and D0→4 checked separately.',
    gate='Positive D0-2, D3 (at least three of five parts), D4, late, all, weighted late and all and direct contact gain and transfer. Dates extensively reused.')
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
    mean=d@np.asarray(model['coef'])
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
    return dict(inside=select(accept),unanimous=select(accept&unanimous),normalized=select(accept&(gain[right]>=gain[left])))
def check(b,base,d):
    rank=np.arange(len(base))-np.repeat(b.starts,b.sizes)
    old=np.lexsort((b.d.item,-base,b.d.group))
    after=np.lexsort((b.d.item,-base-d,b.d.group))
    changed=old!=after
    assert not np.any(changed&((rank==0)|(rank>=10)))
    n=np.add.reduceat(changed.astype(int),b.starts)
    assert np.isin(n,[0,2]).all()
    np.testing.assert_array_equal(changed,d[old]!=0.)
    return int(changed.sum()//2)
class Backtest:
    def __init__(self):self.records={};self.model={}
    def __call__(self,b,a,z):
        day=int(b.d.name);base=current(b,a,z)[0]
        inp=inputs(b)
        prev=DAYS[day]
        if prev not in self.model:self.model[prev]=fit([self.records[d] for d in prev]) if prev else None
        model=self.model[prev]
        effect=methods(b,a,base,inp,model,heads(b),forecasts(b) if model else None)
        coverage={k:check(b,base,v) for k,v in effect.items()}
        write(OUT/f'coverage_{day}.json',dict(coverage=coverage,train_days=list(prev),observations=model and model['n'],events=model and model['pairs']))
        if day<3:self.records[day]=history(b,a,base,inp[0])
        return {k:base+d for k,d in effect.items()}
def gap():
    from v191.gap import replay,report
    b,a,z=dataset(0)
    model=fit([history(b,a,current(b,a,z)[0],inputs(b)[0])])
    b,a,prior=replay()
    preds=np.stack([np.load(f'/tmp/gap98/gap_networks/{i}.npy') for i in [20262,67031,67049]])
    n85=np.load('/tmp/gap98/gap_networks/85.npy')
    d=methods(b,a,prior,inputs(b,True),model,preds,n85)
    for value in d.values():check(b,prior,value)
    report(b,prior,d,ROOT/'results_v193/gap')
if __name__=='__main__':
    trial('v193/protect.py',SPEC,OUT,Backtest(),NAMES)
    against(OUT,NAMES)
    gap()
