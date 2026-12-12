"""Compare the lift from a real viewed item with the lift from other possible anchors in the same slate."""
from v168.recover import pairs,fit,transfers,examples,torch,OUT as OLD
from v164.context import ROOT,np,pd,current,against,trial,write,digest,PreparedNDCG
OUT=ROOT/'results_v171/contrast'
NAMES=['specific','positive','recent']
SPEC=dict(primary='specific',anchor='V161 repeated',source=digest(ROOT/'v168/recover.py'),
 hypothesis='The retrieval head can prefer typical offers similar to any arbitrary listing in the slate. Estimate a candidate-specific control with evenly spaced anchors in lexical item ID order and retain only the contrast.',
 rule='Train V168 unchanged. For every slate with prior views use up to eight control anchors, each with unit weight. Subtract their mean centered retrieval logits from the viewed-anchor logits before clipping. Controls keep positive lift only, or only previous views 0–48h.',
 gate='Early, D3 (3/5 parts), D4, all, late, weighted all and late positive vs V161. Check contact effects and robustness separately. Dates reused.')
@torch.no_grad()
def individual(model,d):
    pred=model.pair(torch.tensor(d.pair)).numpy().ravel().astype(float)
    mean=np.add.reduceat(pred,d.length.cumsum()-d.length)/d.length
    return pred-np.repeat(mean,d.length)
def controls(b,a):
    active=np.logical_or.reduceat(a[:,8]>0,b.starts)
    starts=b.starts[active];sizes=b.sizes[active]
    n=np.minimum(8,sizes)
    pos=np.arange(n.sum())-np.repeat(n.cumsum()-n,n)
    idx=np.repeat(starts,n)+np.floor((pos+.5)*np.repeat(sizes/n,n)).astype(int)
    assert len(np.unique(idx))==len(idx)
    alt=a.copy()
    alt[:,8]=0;alt[idx,8]=1
    return pairs(b,alt)
def contrast(b,a,model,d):
    fake=controls(b,a)
    total=np.bincount(fake.row,minlength=len(a))
    broad=np.bincount(fake.row,weights=individual(model,fake),minlength=len(a))/np.maximum(1,total)
    lag=np.nan_to_num(a[d.source,10].astype(float),nan=169.)
    weight=np.exp(-lag/96.)*(1+.35*(a[d.source,8]>1))*(a[d.row,8]==0)
    output=individual(model,d)
    def mean(w,signal):
        value=np.bincount(d.row,weights=w*signal,minlength=len(a))
        mass=np.bincount(d.row,weights=w,minlength=len(a))
        return .09*np.clip(value/np.maximum(mass,.5),-1.25,1.25)
    np.testing.assert_allclose(mean(weight,output),transfers(model,a,d)[0],rtol=0.,atol=1.e-9)
    effect=output-broad[d.row]
    z=mean(weight,effect)
    return dict(specific=z,positive=np.maximum(0.,z),recent=mean(weight*(lag<48),effect))
class Visit:
    def __init__(self):self.history=[]
    def __call__(self,b,a,z):
        day=int(b.d.name)
        base=current(b,a,z)[0]
        d=pairs(b,a)
        if day==0:delta={k:np.zeros_like(base) for k in NAMES}
        else:
            model=fit(self.history,False)
            m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
            ok=m.ideal>0
            actual=m.per_query(base+transfers(model,a,d)[0])[ok]
            old=pd.read_csv(OLD/'per_query.csv.gz',float_precision='round_trip').set_index('query_index')
            np.testing.assert_array_equal(old.loc[m.group_ids[ok],'affinity'],actual)
            delta=contrast(b,a,model,d)
        if day<3:self.history.append(examples(d))
        assert all(not np.any(v[a[:,8]>0]) for v in delta.values())
        print(day,'ok',flush=True)
        return {k:base+v for k,v in delta.items()}
if __name__=='__main__':
    torch.set_num_threads(1)
    trial('v171/contrast.py',SPEC,OUT,Visit(),NAMES)
    against(OUT,NAMES)
