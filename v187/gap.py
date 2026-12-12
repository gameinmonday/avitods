"""Reapply the deterministic V183 and V187 rules to the complete-history D0→D4 replay."""
from v186.context import dataset,PreparedNDCG,ROOT,np,pd,ci,digest,original,write
from v183.duplicate import shifts,WORDS
from v187.permuted import changes,encode
from v180.context import current as before
import json
OUT=ROOT/'results_v187/gap'
def main():
    archive=ROOT/'results_v183/gap/.scratch'
    assert digest(archive/'base_full.npy')==json.loads((archive/'trial.json').read_text())['base_full_sha256']
    b,a,z=dataset(4)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    assert ok.sum()==6397
    base=np.load(archive/'base_full.npy')
    x=np.load(WORDS/'signatures_train.npy',mmap_mode='r')[b.d.rows,0]
    offset=shifts(b,a,x)['expensive']
    np.testing.assert_array_equal(offset,np.load(archive/'offsets.npz')['expensive_0'])
    prior=base+offset
    assert abs(m.mean(prior)-.3077665535445751)<1e-14
    group=original().set_index('query_index').loc[m.group_ids[ok],'component'].to_numpy()
    oof=before(b,a,z)[0]+offset
    ref=pd.read_csv(ROOT/'results_v187/units/per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[m.group_ids[ok]]
    out=[]
    def actions(v):
        rank=np.arange(len(v))-np.repeat(b.starts,b.sizes)
        r=np.lexsort((b.d.item,-v,b.d.group))
        y=b.d.y[r]
        t=(y==3)*(rank<10)
        cnt=np.add.reduceat(t.astype(int),b.starts)[ok]
        gain=np.add.reduceat(3*t/np.log2(2+rank),b.starts)[ok]/m.ideal[ok]
        return cnt.sum(),gain.mean()
    n0,c0=actions(prior)
    for k,d in changes(b,a,encode([4])[b.d.rows]).items():
        np.testing.assert_array_equal(m.per_query(oof+d)[ok],ref[k])
        v=prior+d
        delta=m.per_query(v)[ok]-m.per_query(prior)[ok]
        info=ci(delta,np.ones(len(delta)),group)
        n,c=actions(v)
        out.append(dict(model=k,n=len(delta),ndcg=m.mean(v),v183=m.mean(prior),delta=delta.mean(),
                 low95=info['ci95'][0],high95=info['ci95'][1],contact_slots=int(n-n0),contact_delta=c-c0))
    OUT.mkdir(exist_ok=True,parents=True)
    t=pd.DataFrame(out)
    t.to_csv(OUT/'full.csv',index=False)
    print(t.to_string(index=False))
if __name__=='__main__':main()
