"""Subtract the average affinity for the complete slate. Test stability to which control anchors are used."""
from v171.contrast import OUT as ORIGINAL,pairs,fit,individual,contrast,examples,torch
from v164.context import ROOT,np,pd,current,against,trial,PreparedNDCG,digest
OUT=ROOT/'results_v173/uniform'
NAMES=['all_items','fresh','other_half']
SPEC=dict(primary='all_items',anchor='V161 repeated',sources={p:digest(ROOT/p) for p in ('v168/recover.py','v171/contrast.py')},
 hypothesis='Subtract the expected pair logit from a uniform random anchor other than the candidate itself. Check that lexical order and the eight chosen controls in V171 are unimportant.',
 rule='All anchors in each slate with prior views, blocked to limit memory. Controls use only recent actual views or exclude every one of the eight control items from the control average when possible. No change to training.',
 gate='Early, D3 with 3/5 parts, D4, all, late, weighted all and late positive vs V161. Check contacts, embargo and missing history. Historical dates reused.')
def full(b,a,net,d):
    active=np.logical_or.reduceat(a[:,8]>0,b.starts)
    starts=b.starts[active];sizes=b.sizes[active]
    n=np.minimum(8,sizes)
    pos=np.arange(n.sum())-np.repeat(n.cumsum()-n,n)
    ix=np.repeat(starts,n)+np.floor((pos+.5)*np.repeat(sizes/n,n)).astype(int)
    seen=np.zeros(len(a),bool);seen[ix]=True
    total=np.zeros((2,len(a)));count=total.copy()
    for j in range(0,sizes.max(),8):
        al=a.copy();al[:,8]=0
        idx=starts[:,None]+np.arange(j,j+8)
        idx=idx[idx<(starts+sizes)[:,None]]
        al[idx,8]=1
        samp=pairs(b,al)
        if not len(samp.row):continue
        vals=individual(net,samp)
        for k,flag in enumerate([seen[samp.source],~seen[samp.source]]):
            total[k]+=np.bincount(samp.row[flag],weights=vals[flag],minlength=len(a))
            count[k]+=np.bincount(samp.row[flag],minlength=len(a))
    np.testing.assert_array_equal(count.sum(0),np.repeat(active*(b.sizes-1),b.sizes))
    mean=total.sum(0)/np.maximum(1,count.sum(0))
    old=total[0]/np.maximum(1,count[0])
    complement=np.where(count[1]>0,total[1]/np.maximum(1,count[1]),mean)
    v=individual(net,d)
    t=np.nan_to_num(a[d.source,10].astype(float),nan=169.)
    w=np.exp(-t/96.)*(1+.35*(a[d.source,8]>1))*(a[d.row,8]==0)
    def calc(mu,w):
        mass=np.bincount(d.row,weights=w,minlength=len(a))
        value=np.bincount(d.row,weights=w*(v-mu[d.row]),minlength=len(a))
        return .09*np.clip(value/np.maximum(mass,.5),-1.25,1.25)
    return dict(all_items=calc(mean,w),fresh=calc(mean,w*(t<48)),other_half=calc(complement,w)),calc(old,w)
class Probe:
    def __init__(self):self.history=[]
    def __call__(self,b,a,z):
        day=int(b.d.name)
        base=current(b,a,z)[0]
        d=pairs(b,a)
        delta={k:np.zeros_like(base) for k in NAMES}
        if day:
            net=fit(self.history,False)
            delta,old=full(b,a,net,d)
            m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
            ok=m.ideal>0
            ref=pd.read_csv(ORIGINAL/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
            np.testing.assert_array_equal(m.per_query(base+old)[ok],ref.loc[m.group_ids[ok],'specific'])
        if day<3:self.history.append(examples(d))
        print(day,'done',flush=True)
        return {k:base+v for k,v in delta.items()}
if __name__=='__main__':
    torch.set_num_threads(1)
    trial('v173/uniform.py',SPEC,OUT,Probe(),NAMES)
    against(OUT,NAMES)
