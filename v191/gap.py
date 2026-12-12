"""Common D0-only fit test for corrections applied after V183."""
import json
from v186.context import dataset,PreparedNDCG,ROOT,np,pd,ci,digest,original,write
from v183.duplicate import shifts,WORDS
def replay():
    archive=ROOT/'results_v183/gap/.scratch'
    assert digest(archive/'base_full.npy')==json.loads((archive/'trial.json').read_text())['base_full_sha256']
    b,a,_=dataset(4)
    base=np.load(archive/'base_full.npy')
    x=np.load(WORDS/'signatures_train.npy',mmap_mode='r')[b.d.rows,0]
    offset=shifts(b,a,x)['expensive']
    np.testing.assert_array_equal(offset,np.load(archive/'offsets.npz')['expensive_0'])
    return b,a,base+offset
def report(b,prior,adjustments,out):
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    assert ok.sum()==6397 and abs(m.mean(prior)-.3077665535445751)<1e-14
    group=original().set_index('query_index').loc[m.group_ids[ok],'component'].to_numpy()
    rows=[]
    def actions(v):
        rank=np.arange(len(v))-np.repeat(b.starts,b.sizes)
        r=np.lexsort((b.d.item,-v,b.d.group))
        y=b.d.y[r]
        t=(y==3)*(rank<10)
        cnt=np.add.reduceat(t.astype(int),b.starts)[ok]
        gain=np.add.reduceat(3*t/np.log2(2+rank),b.starts)[ok]/m.ideal[ok]
        nopen=np.add.reduceat(((y==1)&(rank<10)).astype(int),b.starts)[ok]
        return cnt.sum(),gain.mean(),nopen.sum()
    n0,c0,o0=actions(prior)
    for k,d in adjustments.items():
        v=prior+d
        delta=m.per_query(v)[ok]-m.per_query(prior)[ok]
        info=ci(delta,np.ones(len(delta)),group)
        n,c,o=actions(v)
        rows.append(dict(scenario='full',model=k,n=len(delta),ndcg=m.mean(v),v183=m.mean(prior),delta=delta.mean(),
                 low95=info['ci95'][0],high95=info['ci95'][1],contact_slots=int(n-n0),contact_delta=c-c0,
                 open_slots=int(o-o0),open_delta=delta.mean()-c+c0,wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    out.mkdir(exist_ok=True,parents=True)
    t=pd.DataFrame(rows)
    t.to_csv(out/'full.csv',index=False)
    print(t.to_string(index=False))
def main():
    from v191.value import fit,history,score_adjustments,odds
    model=fit([history(0)])
    b,a,prior=replay()
    report(b,prior,score_adjustments(b,a,prior,odds(b,True),model),ROOT/'results_v191/gap')
if __name__=='__main__':main()
