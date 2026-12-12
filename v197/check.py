"""Cold D0→4 comparisons of deterministic within-slate changes over V183."""
from v186.context import dataset,PreparedNDCG,ROOT,np,pd,ci,digest,original,write,current
from v183.duplicate import shifts,WORDS
from v197.cache import codes
import json
def gapbase(b,a):
    archive=ROOT/'results_v183/gap/.scratch'
    assert digest(archive/'base_full.npy')==json.loads((archive/'trial.json').read_text())['base_full_sha256']
    base=np.load(archive/'base_full.npy')
    x=np.load(WORDS/'signatures_train.npy',mmap_mode='r')[b.d.rows,0]
    offset=shifts(b,a,x)['expensive']
    np.testing.assert_array_equal(offset,np.load(archive/'offsets.npz')['expensive_0'])
    return base+offset
def check(num,fn,trial):
    b,a,z=dataset(4)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    assert ok.sum()==6397
    prior=gapbase(b,a)
    assert abs(m.mean(prior)-.3077665535445751)<1e-14
    group=original().set_index('query_index').loc[m.group_ids[ok],'component'].to_numpy()
    oof=current(b,a,z)[0]
    ref=pd.read_csv(trial/'per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[m.group_ids[ok]]
    out=[]
    def actions(v):
        rank=np.arange(len(v))-np.repeat(b.starts,b.sizes)
        r=np.lexsort((b.d.item,-v,b.d.group))
        y=b.d.y[r]
        t=(y==3)*(rank<10);u=(y==1)*(rank<10)
        cnt=np.add.reduceat(t.astype(int),b.starts)[ok]
        opened=np.add.reduceat(u.astype(int),b.starts)[ok]
        gain=np.add.reduceat(3*t/np.log2(2+rank),b.starts)[ok]/m.ideal[ok]
        return cnt.sum(),gain.mean(),opened.sum()
    n0,c0,o0=actions(prior)
    x=codes()[b.d.rows]
    for k,s in fn(b,a,x,oof).items():
        np.testing.assert_array_equal(m.per_query(s)[ok],ref[k])
    for k,v in fn(b,a,x,prior).items():
        delta=m.per_query(v)[ok]-m.per_query(prior)[ok]
        info=ci(delta,np.ones(len(delta)),group)
        n,c,o=actions(v)
        out.append(dict(model=k,n=len(delta),ndcg=m.mean(v),v183=m.mean(prior),delta=delta.mean(),
                 low95=info['ci95'][0],high95=info['ci95'][1],contact_slots=int(n-n0),contact_delta=c-c0,
                 open_slots=int(o-o0),wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    dest=ROOT/f'results_v{num}/gap'
    dest.mkdir(exist_ok=True,parents=True)
    t=pd.DataFrame(out)
    t.to_csv(dest/'full.csv',index=False)
    print(t.to_string(index=False))
if __name__=='__main__':
    from v197.bounds import options,OUT
    check(197,options,OUT)
