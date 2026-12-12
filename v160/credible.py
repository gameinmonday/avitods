"""One near-indifferent adjacent pair where the conditional contact propensity rises across heads."""
from v151.context import current,against,trial,ROOT,write,np,pd,digest
from v112.verify import read
from v109.verify import heads,forecasts,OUT as MODEL
OUT=ROOT/'results_v160/credible'
NAMES=['credible','border','proportional']
SPEC=dict(primary='credible',anchor='V150 both',sources={p:digest(ROOT/p) for p in ['v112/model.py','v67/vote.py','v109/verify.py']},
    motivation='Correct the cost of a contact only where both independent systems give nearly equal opening probabilities, and the conditional propensity favors the lower item consistently. This tests a local utility discrepancy instead of a global boost.',
    rule='One adjacent pair in ranks 1..11. V150 gap <=.10. Predicted action within a factor 1.12 under V6 bag and V112. Require contact propensity rising in every V6 seed and improved V112 normalized contact mass. Mean log conditional contact ratio minus its cross-seed sd at least log(1.25). Require posterior gain favored by V109 and V112. Maximize estimated incremental DCG gain times positional discount difference. Controls restrict to #10 or drop the uncertainty margin.',
    gate='Positive all, early, D3 with at least three folds, D4, late, weighted all and late vs V150. Nonnegative direct opening component, positive contacts. Repeated dates.')
def signals(b):
    if b.d.name=='0':
        b.d.fold=np.full(len(b.d.rows),-1,dtype=np.int8)
        for j in range(2):
            ids=np.load(ROOT/f'results_all_days/work/day0_fold{j}/split/test_rows.npy')
            b.d.fold[np.searchsorted(b.d.rows,ids)]=j
        assert np.all(b.d.fold>=0)
    p=heads(b).astype(float)
    act=p[:,:,1]+p[:,:,2]
    cond=p[:,:,2]/np.maximum(act,1.e-16)
    extra=read(b)
    normalized=forecasts(b,MODEL).astype(float).prod(1)
    return act.mean(0),np.log(cond.clip(min=1.e-16)),extra,normalized
def swap(b,s,signals):
    a,r,h,g=signals
    order=np.lexsort((b.d.item,-s,b.d.group))
    position=np.arange(len(order))-np.repeat(b.starts,b.sizes)
    tied=(s[order[1:]]==s[order[:-1]])&(position[1:]>0)
    any_tie=np.r_[False,tied]|np.r_[tied,False]
    k=np.flatnonzero((position[1:]>0)&(position[1:]<=10)&~any_tie[1:]&~any_tie[:-1])
    left=order[k];right=order[k+1];rank=position[k+1]
    up=r[:,right]-r[:,left]
    def paired(p):return abs(np.log(p[right]/p[left]))<np.log(1.12)
    close=(s[left]-s[right]<=.10)&paired(a)&paired(h['act'])
    contact=(up.min(0)>0)&(h['contact_gain'][right]>h['contact_gain'][left])
    gain=(g[right]>g[left])&(h['utility'][right]>h['utility'][left])
    mask=close&contact&gain
    certain=mask&(up.mean(0)-up.std(0)>=np.log(1.25))
    disc=1/np.log2(rank+1)-np.where(rank<10,1/np.log2(rank+2),0.)
    importance=disc*((g[right]-g[left])+(h['utility'][right]-h['utility'][left]))
    meta={}
    def apply(name,selected):
        i=np.flatnonzero(selected)
        group=b.d.group[left[i]]
        pos=np.lexsort((k[i],-importance[i],group))
        keep=i[pos[np.unique(group[pos],return_index=True)[1]]]
        out=s.copy();out[left[keep]]=s[right[keep]];out[right[keep]]=s[left[keep]]
        meta[name]=dict(changed=len(keep),by_rank=np.bincount(rank[keep],minlength=11).tolist())
        return out
    scores={k:apply(k,v) for k,v in zip(NAMES,[certain,certain&(rank==10),mask&(up.mean(0)>=np.log(1.25))])}
    write(OUT/f'coverage_{b.d.name}.json',meta)
    return scores
def score(b,a,z):
    return swap(b,current(b,a,z)[0],signals(b))
if __name__=='__main__':
    trial('v160/credible.py',SPEC,OUT,score,NAMES)
    against(OUT,NAMES)
