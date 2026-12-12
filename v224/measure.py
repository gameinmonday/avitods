"""Hold out one or more full days and evaluate the frozen upper layers on fresh V3 scores."""
from v213.measure import scores,original,dataset,observe,compare,PreparedNDCG
from v224.transport import COMBOS,OUT,CACHE,SEEDS,np,pd,score,digest,json
from v219.graph import apply
from v180.context import ordered
from v222.guard import vote,evidence
from v223.rule import effects
NAMES=['v3','sequence','joint','graph','six','no_graph','memory','union']
TESTS=[('joint','v3'),('graph','joint'),('six','joint'),('six','graph'),('no_graph','joint'),('six','v3'),('six','sequence'),('memory','six'),('memory','joint'),('memory','v3'),('union','six')]
def graph(h,d):
    f=CACHE/f'graph_{h}_{d}.npy'
    ref=json.loads((OUT/'graph.json').read_text())
    assert digest(f)==ref['scores'][f'{h}_{d}']['sha']
    x=np.load(f)
    return x[:,0],x[:,1],np.zeros(len(x))
def predict(b,frozen,g,logits,a):
    base=ordered(b,frozen['sequence'],frozen['joint'])
    step=ordered(b,base,apply(b,base,g)['joint'])
    net=evidence(b,logits)
    six=vote(b,step,net,6)
    prices=effects(b,a)
    return {k:frozen[k] for k in ['v3','sequence','joint']}|dict(graph=step,six=six,no_graph=vote(b,base,net,6),memory=six+prices['memory'],union=six+prices['union'])
def evaluate(b,pred):
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    values={k:observe(b,m,ok,s) for k,s in pred.items()}
    for k in NAMES:
        np.testing.assert_allclose(values[k][:,0],m.per_query(pred[k])[ok],atol=2.e-15,rtol=0.)
        if k not in ('v3','memory','union'):np.testing.assert_array_equal(values[k][:,2:],values['sequence'][:,2:])
    meta=original().set_index('query_index').loc[m.group_ids[ok]]
    return values,meta
def report(samples,dest):
    sums=[];tests=[]
    def record(data,frame,train,d,skip):
        g=pd.MultiIndex.from_frame(frame[['day','component']])
        w=frame.pooled_odds.clip(.2,5.).to_numpy()
        info=dict(fit=train,day=d,skipped=skip)
        sums.append(dict(**info,n=len(frame),**{k:x[:,0].mean() for k,x in data.items()}))
        for k,r in TESTS:tests.append(dict(**info,ref=r,**compare(k,data[r],data[k],g,w)))
    for (h,d),(values,meta) in samples.items():record(values,meta,h,d,d-h)
    for skipped in (1,2):
        chunk=[v for (h,d),v in samples.items() if d-h==skipped]
        values={k:np.concatenate([x[0][k] for x in chunk]) for k in NAMES}
        record(values,pd.concat([x[1] for x in chunk]),'rolling','pooled',skipped)
    dest.mkdir(exist_ok=True,parents=True)
    table=pd.DataFrame(sums)
    table.to_csv(dest/'summary.csv',index=False)
    pd.DataFrame(tests).rename(columns={'v183':'baseline'}).to_csv(dest/'paired.csv',index=False)
    print(table.round(7).to_string(index=False),flush=True)
def main():
    before=pd.read_csv(OUT.parent/'results_v213/checks/summary.csv')
    samples={}
    for h,d in COMBOS:
        b,a,_=dataset(d)
        base=scores(b,a,h,d)
        x=np.stack([score(s,h,d) for s in SEEDS]).astype(float)
        val,meta=evaluate(b,predict(b,base,graph(h,d),x,a))
        r=before.loc[(before.fit==str(h))&(before.day==str(d))].iloc[0]
        for k in ('v3','sequence','joint'):assert abs(val[k][:,0].mean()-r[k])<1e-14
        print('checked',h,d,len(meta),flush=True)
        samples[h,d]=val,meta
    report(samples,OUT/'checks')
if __name__=='__main__':main()
