"""Freeze V109 row scores and verify all evaluated slates before using them in further trials."""
from types import SimpleNamespace as NS
import json
from v114.ablate import decompose,ROOT,np,pd,write
from v47.posterior import frozen
from v19.bench import Boundary,digest,PreparedNDCG,report,array
from v111.contacts import against
from evaluate import group_starts
OUT=ROOT/'results_v138/cache'
REF=ROOT/'results_v109/combined/per_query.csv.gz'

def make():
    ref=pd.read_csv(REF,float_precision='round_trip').set_index('query_index')
    OUT.mkdir(exist_ok=True,parents=True)
    info={}
    for day in range(5):
        b=Boundary(day,labels=True)
        a,base,_,v=frozen(b)
        z=decompose(b,a,base,v)[0]['v109']
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y);ok=m.ideal>0
        np.testing.assert_array_equal(ref.loc[m.group_ids[ok],'veto'],m.per_query(z)[ok])
        np.testing.assert_array_equal(b.d.rows,np.flatnonzero(np.load(ROOT/'cache/day_train.npy',mmap_mode='r')==day))
        dist=OUT/f'day{day}.npy'
        np.save(dist,z)
        info[str(day)]=dict(rows=len(z),all=len(b.starts),eligible=int(ok.sum()),score_hash=digest(dist),ndcg=m.mean(z))
        print(day,len(z),info[str(day)]['ndcg'],flush=True)
    write(OUT/'manifest.json',dict(source=digest(REF),days=info))
def dataset(day):
    meta=json.loads((OUT/'manifest.json').read_text())
    dist=OUT/f'day{day}.npy'
    assert digest(dist)==meta['days'][str(day)]['score_hash']
    z=np.load(dist,mmap_mode='r')
    def arr(k):return np.load(ROOT/f'cache/{k}_train.npy',mmap_mode='r')
    ix=np.flatnonzero(arr('day')==day)
    group=arr('g')[ix]
    starts=group_starts(group);sizes=np.diff(np.r_[starts,len(ix)])
    b=NS(starts=starts,sizes=sizes,d=NS(group=group,item=arr('item')[ix],name=str(day),rows=ix,y=arr('y')[ix]))
    return b,arr('X')[ix],z
def trial(file,spec,out,fn,names):
    manifest=OUT/'manifest.json'
    if not manifest.is_file():make()
    assert digest(REF)==json.loads(manifest.read_text())['source']
    design={**spec,'sha256':digest(ROOT/file),'manifest':digest(manifest)}
    path=out/'choice.json'
    if path.is_file() and json.loads(path.read_text())!=design:raise ValueError('Different experiment')
    write(path,design)
    ref=pd.read_csv(REF,float_precision='round_trip').set_index('query_index')
    frames=[];direct=[]
    for day in range(5):
        b,x,z=dataset(day)
        result=fn(b,x,z)
        assert list(result)==names
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        valid=m.ideal>0
        q=ref.loc[m.group_ids[valid],['day','fold','n_contacts','v12','v3','v15','blend99','pooled_odds','veto']].reset_index().rename(columns={'veto':'v109'})
        np.testing.assert_array_equal(q.v109,m.per_query(z)[valid])
        for k,s in dict(v109=z,**result).items():
            assert np.isfinite(s).all() and s.shape==z.shape
            gains=np.zeros((len(q),2));slots=np.zeros((len(q),2),np.int64)
            positions=np.cumsum(valid)-1
            for rows,ix in m._blocks:
                ok=valid[rows];idx=ix[ok];ind=positions[rows[ok]]
                if not len(ind):continue
                order=np.argsort(-s[idx],axis=1,kind='stable')[:,:10]
                y=b.d.y[np.take_along_axis(idx,order,axis=1)]
                w=m.discount[:y.shape[1]]
                for j,t in enumerate((1,3)):
                    gains[ind,j]=((y==t)@w)*t/m.ideal[rows[ok]]
                    slots[ind,j]=(y==t).sum(1)
            actual=m.per_query(s)[valid]
            np.testing.assert_allclose(gains.sum(1),actual,atol=6e-16,rtol=0)
            if k!='v109':q[k]=actual
            direct.append(dict(day=day,name=k,n=len(q),weighted_opens=gains[:,0].sum(),weighted_contacts=gains[:,1].sum(),
                     open_slots=int(slots[:,0].sum()),contact_slots=int(slots[:,1].sum())))
        frames.append(q)
    df=pd.concat(frames,ignore_index=True)
    report(df,names,out)
    against(out,names)
    pd.DataFrame(direct).to_csv(out/'actions.csv',index=False)
if __name__=='__main__':make()
