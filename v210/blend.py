"""Check both the edge exchange and the full ensemble against frozen V209."""
from v210.against import current,zscore,paired,cold,rerank,middle,np,pd,ROOT,trial,write,digest,PreparedNDCG
from v210.train import get,SEEDS,MODES
OUT=ROOT/'results_v210/duel'
NAMES=['exchange','duel','local','message','unrestricted','inner','confident','expected']
SPEC=dict(primary='exchange',anchor='V209 joint',seeds=SEEDS,modes=MODES,
   source={f:digest(ROOT/f) for f in ['v210/train.py','v210/graph.py','v210/records.py','v210/against.py']},
   plan='Use all three seeds for each mode and average parameters over epochs 3-5. D0 unchanged. D1,D2,D3+D4 are scored from D0,D0–1,D0–2 respectively, and again from D0 for the D4 gap test. Compare the conserved redistribution component to the full and local logits, and training with vs without the soft NDCG term.',
   rule='Use .04 times centered and scaled duel logits or .025 times the centered pure exchange, inside top ten. Test unrestricted changes, inner places 4-10, and exchange when all seeds have the same sign. The expected variant uses the action logit plus the log contact bonus.',
   gate='Positive D1+2, each late day and at least three D3 parts, full gap, normal and weighted late and all. Inspect contact contribution. Reused data.')
def evaluate(b,s,h,rec):
    day=int(b.d.name)
    if not day:return {k:s.copy() for k in NAMES}
    vec={mode:np.stack([get(mode,h,seed,day) for seed in SEEDS]).astype(float) for mode in MODES}
    avg={k:v.mean(0) for k,v in vec.items()}
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    for k,arrays in vec.items():
        for seed,v in zip([*SEEDS,'mean'],[*arrays,avg[k]]):
            rec.append(dict(day=day,h=h,mode=k,seed=seed,n=int((m.ideal>0).sum()),ndcg=m.mean(v[:,0]),local=m.mean(v[:,1]),action=m.mean(v[:,2])))
    x=avg['duel']
    flow=vec['duel'][:,:,0]-vec['duel'][:,:,1]
    exch=.025*zscore(b,flow.mean(0))
    agree=(np.abs(np.sign(flow).sum(0))==len(SEEDS))
    delta=.04*zscore(b,x[:,0])
    expected=x[:,2]+np.log1p(2/(1.+np.exp(-x[:,3])))
    return dict(exchange=rerank(b,s,exch),duel=rerank(b,s,delta),local=rerank(b,s,.04*zscore(b,avg['local'][:,0])),
         message=rerank(b,s,.04*zscore(b,avg['message'][:,0])),unrestricted=s+delta,inner=middle(b,s,exch),
         confident=rerank(b,s,exch*agree),expected=rerank(b,s,.04*zscore(b,expected)))
if __name__=='__main__':
    records=[]
    trial('v210/blend.py',SPEC,OUT,lambda b,a,z:evaluate(b,current(b,a,z),min(int(b.d.name),3),records),NAMES)
    paired(OUT,NAMES)
    cold(OUT,lambda b,a,s:evaluate(b,s,1,records))
    pd.DataFrame(records).to_csv(OUT/'standalone.csv',index=False)
