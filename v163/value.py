"""Price implied by the offer and price relative to the other candidates have different meanings."""
from v151.context import ROOT,trial,against,digest,current,write
from v163.early import factors,OUT,np,pd
NAMES=['tier','bargain','premium']
SPEC=dict(primary='tier',anchor='V150 both',source={f:digest(ROOT/f) for f in ('v163/early.py','v163/prior.py','nn.py')},
    train='Past day(s) only. Last available day of each item. Day 0 unchanged. Days 3 and 4 both receive an estimate fitted on 0–2. No future token counts or target data in price fit.',
    hypothesis='A relatively expensive proposal indicated by title can be appealing both at a discount and at a visibly higher price. Cheap titles near the median can be less appealing.',
    development='Days 1 and 2, V150 softmax on top16. Crossed bins at ±0.35 log points. Offers with high inferred tier and lower actual price exceed predicted mass by 10%, high/high by 5%. Low tier and mid price fall short by 7%.',
    rule='At least 60% of words known 12+ times. Log price and predicted log price vs their slate medians. High/low +.09, high/high +.045, low/mid −.06. Controls isolate discount and premium boosts.',
    gate='Early, D3 with 3/5 parts, D4, late, all, weighted all and late positive. Check direct contact effect, temporal gap and absence of history. Historical dates reused.')
def adjustments(b,a,prior):
    _,_,price,tier,ok=factors(b,a,prior)
    good=ok&(tier>.35)
    deal=.09*(good&(price<=-.35))
    high=.045*(good&(price>.35))
    low=-.06*(ok&(tier<=-.35)&(price>-.35)&(price<=.35))
    return dict(tier=deal+high+low,bargain=deal,premium=high)
def predict(b,a,z):
    base=current(b,a,z)[0]
    prior=np.load(OUT/'train.npy',mmap_mode='r')[b.d.rows]
    d=adjustments(b,a,prior)
    if b.d.name=='0':assert not np.any(d['tier'])
    write(OUT/f'coverage_{b.d.name}.json',{k:dict(rows=int((v!=0).sum()),queries=int(np.logical_or.reduceat(v!=0,b.starts).sum())) for k,v in d.items()})
    return {k:base+v for k,v in d.items()}
if __name__=='__main__':
    trial('v163/value.py',SPEC,OUT,predict,NAMES)
    against(OUT,NAMES)
