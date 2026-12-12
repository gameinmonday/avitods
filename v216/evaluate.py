"""Average all seven networks. Protect the current leaders and test sign agreement."""
from v216.seed import SEEDS,ORIGINAL,raw,Blocks
from v210.against import paired,cold,ROOT,trial,write,digest,np,pd,PreparedNDCG,verify,ordered,middle,rerank
from v203.check import anchor,zscore,reference
from v209.combine import offsets,changes
from v200.evaluate import source
OUT=ROOT/'results_v216/sets'
NAMES=['average','parallel','agreement','pool','first3']
SPEC=dict(primary='average',anchor='V209 joint',seeds=SEEDS,
    source={p:digest(ROOT/p) for p in ['v216/seed.py','v215/position.py','v203/model.py','v203/train.py','v210/against.py']},
    rule='Seven fixed initializations, no seed selection. D0 two complementary folds by query signature. Other days chronological V203. Add .04 times z of mean logit within V209 places 4-10, or do this jointly with the price adjustment. Controls for pure mean of z values, all signs agreeing, and the original three-network mean. Days reused.',
    gate='Positive D0-2, both D3 and D4, 3/5 D3 groups, weighted late/all and D0 to D4. Check actions and mask propagation.')
def shifts(b,scores):
    z=np.stack([zscore(b,x) for x in scores])
    mean=zscore(b,scores.mean(0))
    return dict(average=.04*mean,parallel=.04*mean,agreement=.04*mean*(np.abs(np.sign(z).sum(0))==len(z)),pool=.04*z.mean(0),first3=.04*zscore(b,scores[:3].mean(0)))
def positions(b,v204,price,delta):
    v209=ordered(b,v204,middle(b,v204,price))
    return {k:(middle(b,v204,price+x) if k=='parallel' else middle(b,v209,x)) for k,x in delta.items()}
def predict(d,b,a,prev,rows,gap=False):
    day=int(b.d.name);h=1 if gap else min(day,3)
    v204=ordered(b,prev,rerank(b,prev,offsets(b,a,gap)['directed']))
    price=changes(b,a)['combined']
    v209=ordered(b,v204,middle(b,v204,price))
    if not gap:verify(b,v209,ROOT/'results_v209/combined','joint')
    scores=np.stack([raw(d,seed,day,h) for seed in SEEDS]).astype(float)
    metric=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=metric.ideal>0
    delta=shifts(b,scores)
    pred=positions(b,v204,price,delta)
    if not gap and day:verify(b,pred['first3'],ROOT/'results_v215/placement','after')
    for seed,values in zip([*SEEDS,'first3','all'],[*scores,scores[:3].mean(0),scores.mean(0)]):
        rank=middle(b,v209,.04*zscore(b,values))
        rows.append(dict(h=h,day=day,seed=seed,groups=int(ok.sum()),solo=metric.mean(values),blended=metric.mean(rank),ref=metric.mean(v209),gain=metric.mean(rank)-metric.mean(v209)))
    return pred
if __name__=='__main__':
    d=Blocks('train')
    direct=[]
    trial('v216/evaluate.py',SPEC,OUT,lambda b,a,z:predict(d,b,a,anchor(b,a,z),direct),NAMES)
    paired(OUT,NAMES)
    def gap(b,a,ref):
        prev=reference(b,a,source('gap')[2])
        return predict(d,b,a,prev,direct,True)
    cold(OUT,gap)
    pd.DataFrame(direct).to_csv(OUT/'seeds.csv',index=False)
