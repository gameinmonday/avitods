"""Estimate the incremental utility of attention, semantic biases and standalone logits."""
from v203.check import anchor,zscore,paired,cold,rerank,np,pd,ROOT,trial,write,digest,PreparedNDCG
from v203.train import load
from v196.interior import edit
import sys
SEEDS=[203101,203102,203103]
MODES=['edge','plain','local']
NAMES=['context','plain','isolated','delta','mixture','middle','conversion']
def net(mode,seeds,h,day):
    return np.mean([load(mode,s,h,day) for s in seeds],axis=0,dtype=np.float64)
def transform(b,base,s):
    e=s['edge'];new=e[:,0]
    ctx=.04*zscore(b,new)
    conditional=e[:,1]+np.log1p(2/(1.+np.exp(-e[:,2])))
    return dict(context=rerank(b,base,ctx),plain=rerank(b,base,.04*zscore(b,s['plain'][:,0])),
                isolated=rerank(b,base,.04*zscore(b,s['local'][:,0])),
                delta=rerank(b,base,.025*zscore(b,new-e[:,3])),
                mixture=base+ctx,middle=edit(b,base,{i:ctx for i in range(3)})['middle'],
                conversion=rerank(b,base,.04*zscore(b,conditional)))
def run(seeds,name):
    out=ROOT/f'results_v203/{name}'
    spec=dict(primary='context',anchor='V201 follow',seeds=seeds,modes=MODES,
        source={p:digest(ROOT/p) for p in ['v203/data.py','v203/model.py','v203/train.py','v203/check.py','v196/interior.py']},
        rule='Use chronological OOF logits only, D0 unchanged. Compare set, neutral attention and local model at same .04 z-score weight inside 10. Separate auxiliary measures for attention-only component, full reranking, inner 4-10, and action logit plus conditional contact value.',
        gate='D1–2 and both D3 and D4, weighted and normal, contact and D0→4. Dates reused. Seed 203101 independently, then fixed three-seed mean across all controls.')
    records=[]
    def execute(b,a,ref,h):
        day=int(b.d.name)
        s={m:net(m,seeds,h,day) for m in MODES}
        if h>1 or day==1:
            metric=PreparedNDCG(b.d.group,b.d.item,b.d.y)
            for k,x in s.items():
                records.append(dict(h=h,day=day,mode=k,n=int((metric.ideal>0).sum()),ndcg=metric.mean(x[:,0]),own=metric.mean(x[:,3]),action=metric.mean(x[:,1]),reference=metric.mean(ref)))
        return transform(b,ref,s)
    def score(b,a,z):
        ref=anchor(b,a,z);day=int(b.d.name)
        if day==0:return {k:ref.copy() for k in NAMES}
        return execute(b,a,ref,min(3,day))
    trial('v203/blend.py',spec,out,score,NAMES)
    paired(out,NAMES)
    direct=pd.DataFrame(records)
    direct.to_csv(out/'standalone.csv',index=False)
    print(direct.round(6),flush=True)
    cold(out,lambda b,a,ref:execute(b,a,ref,1))
if __name__=='__main__':
    run(SEEDS[:1],'first') if 'first' in sys.argv else run(SEEDS,'averaged')
