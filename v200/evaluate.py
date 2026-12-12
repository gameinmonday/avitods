"""Common comparisons to V183, including a replay after three missing calendar days."""
from v186.context import current,dataset,ROOT,np,pd,PreparedNDCG,digest,original,write,ci
from v183.duplicate import shifts,WORDS
from types import SimpleNamespace as NS
import json
from v200.masks import CACHE,OUT
PLAN=json.loads((ROOT/'results_v183/stress/recipe.json').read_text())
SHARES=np.array(PLAN['shares'])
CUTS=PLAN['cutoffs']
COUNT=PLAN['masks']
assert CUTS==[0,24,48,72,96] and COUNT==12
assert abs(SHARES.sum()-1.)<1.e-12
def source(key):
    cold=key=='gap'
    day=4 if cold else int(key[-1])
    b,a,z=dataset(day)
    m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
    ok=m.ideal>0
    assert ok.sum()=={3:5938,4:6397}[day]
    if cold:
        p=ROOT/'results_v183/gap/.scratch'
        assert digest(p/'base_full.npy')==json.loads((p/'trial.json').read_text())['base_full_sha256']
        x=np.load(WORDS/'signatures_train.npy',mmap_mode='r')[b.d.rows,0]
        d=shifts(b,a,x)['expensive']
        np.testing.assert_array_equal(d,np.load(p/'offsets.npz')['expensive_0'])
        base=np.load(p/'base_full.npy')+d
        assert abs(m.mean(base)-.3077665535445751)<1e-14
    else:base=current(b,a,z)[0]
    meta=original().set_index('query_index').loc[m.group_ids[ok]]
    return b,a,base,m,ok,meta
def observe(b,m,ok,scores):
    assert np.isfinite(scores).all()
    rank=np.arange(len(scores))-np.repeat(b.starts,b.sizes)
    order=np.lexsort((b.d.item,-scores,b.d.group))
    y=m.y[order]
    discount=np.where(rank<10,1./np.log2(2+rank),0.)
    def total(x):return np.add.reduceat(x,b.starts)[ok]
    values=np.stack([total(discount*y)/m.ideal[ok],total(discount*3*(y==3))/m.ideal[ok],total((rank<10)&(y==1)),total((rank<10)&(y==3))],axis=1)
    return values
def compare(name,ref,v,group,w=None):
    if w is None:w=np.ones(len(ref))
    d=v-ref
    info=ci(d[:,0],np.ones(len(v)),group)
    return dict(model=name,n=len(v),clusters=info['clusters'],ndcg=v[:,0].mean(),v183=ref[:,0].mean(),
         delta=info['mean'],low95=info['ci95'][0],high95=info['ci95'][1],weighted=np.average(d[:,0],weights=w),
         contact_delta=d[:,1].mean(),open_delta=(d[:,0]-d[:,1]).mean(),open_slots=d[:,2].sum(),contact_slots=d[:,3].sum(),
         wins=int(np.sum(d[:,0]>1e-14)),losses=int(np.sum(d[:,0]< -1e-14)))
def full(folder,fn):
    b,a,base,m,ok,meta=source('gap')
    out=folder.parent/'gap'
    out.mkdir(exist_ok=True,parents=True)
    ref=observe(b,m,ok,base)
    np.testing.assert_allclose(ref[:,0],m.per_query(base)[ok],atol=2e-15,rtol=0)
    rows=[]
    for k,s in fn(b,a,base).items():
        v=observe(b,m,ok,s)
        np.testing.assert_allclose(v[:,0],m.per_query(s)[ok],atol=2e-15,rtol=0)
        rows.append(compare(k,ref,v,meta.component.to_numpy()))
    t=pd.DataFrame(rows)
    t.to_csv(out/'full.csv',index=False)
    print(t.to_string(index=False),flush=True)
def stream(key):
    path=CACHE/f'{key}.npy'
    receipt=json.loads((OUT/f'{key}.json').read_text())
    assert digest(path)==receipt['sha'] and receipt['order']==[0]+CUTS*COUNT
    return np.load(path,mmap_mode='r')
def compact(b,ok):
    rows=np.flatnonzero(np.repeat(ok,b.sizes))
    sizes=b.sizes[ok]
    return NS(sizes=sizes,starts=sizes.cumsum()-sizes,d=NS(group=b.d.group[rows],item=b.d.item[rows],rows=b.d.rows[rows],name=b.d.name)),rows
def scenarios(x):
    splits=x[1:].reshape(COUNT,len(SHARES),*x.shape[1:])
    each=splits.mean(0)
    return dict(full=x[0],test_mix=np.einsum('t,tqc->qc',SHARES,each),**{str(k):d for k,d in zip(CUTS,each)}),np.einsum('t,rtqc->rqc',SHARES,splits)
def report(samples,ids,names,keys):
    s={k:np.concatenate([samples[tag][k] for tag in keys],axis=1) for k in ['v183',*names]}
    frame=pd.concat([ids[tag] for tag in keys])
    group=pd.MultiIndex.from_frame(frame[['day','component']])
    weight=frame.pooled_odds.clip(.2,5.).to_numpy()
    res,rep=[],[]
    ref,r0=scenarios(s['v183'])
    for k in names:
        scen,reps=scenarios(s[k])
        for kind,x in scen.items():
            res.append(dict(scenario=kind,**compare(k,ref[kind],x,group,weight)))
        for j,(x,base) in enumerate(zip(reps,r0)):
            rep.append(dict(rep=j,**compare(k,base,x,group,weight)))
    return res,rep
def sample(key,factory,folder,names):
    b,a,complete,m,ok,meta=source(key)
    file=stream(key)
    # Exact ordering, with roundoff from recomputing the original sum.
    np.testing.assert_allclose(file[0],complete,rtol=0,atol=2e-15)
    rank=lambda x:np.lexsort((b.d.item,-x,b.d.group))
    np.testing.assert_array_equal(rank(file[0]),rank(complete))
    small,ix=compact(b,ok)
    # Whole eligible slates are copied, and scoring receives no labels.
    f=factory(b,a,key,ix,small)
    metric=PreparedNDCG(small.d.group,small.d.item,b.d.y[ix])
    all_ok=np.ones(len(small.sizes),bool)
    assert np.all(metric.ideal>0)
    collected={k:[] for k in [*names,'v183']}
    for i,base in enumerate(file):
        cut=CUTS[(i-1)%len(CUTS)] if i else 0
        pred=f(base[ix],cut)
        assert list(pred)==list(names)
        for k,x in dict(v183=base[ix],**pred).items():
            o=observe(small,metric,all_ok,x)
            if i==0:
                np.testing.assert_allclose(o[:,0],metric.per_query(x),rtol=0,atol=2e-15)
            collected[k].append(o)
    raw={k:np.stack(v) for k,v in collected.items()}
    tab,parts=scenarios(raw['v183'])
    if key=='gap':
        ref=pd.read_csv(ROOT/'results_v183/gap/paired.csv',dtype={'scenario':str})
        ref=ref[(ref.stratum=='all')&(ref.model=='expensive')&(ref.reference=='v178')]
        check=pd.read_csv(ROOT/'results_v183/gap/replicates.csv')
        np.testing.assert_allclose(parts[:,:,0].mean(1),check[check.model=='expensive'].sort_values('replicate').ndcg,atol=1.e-14,rtol=0)
        expected=pd.read_csv(folder.parent/'gap/full.csv').set_index('model')
        for k in names:assert abs(raw[k][0,:,0].mean()-expected.loc[k,'ndcg'])<1e-14,k
    else:
        ref=pd.read_csv(ROOT/'results_v183/stress/summary.csv',dtype={'scenario':str})
        ref=ref[(ref.period=='day'+key[1])&(ref.model=='expensive')&(ref.ref=='v178')]
        expected=pd.read_csv(folder/'per_query.csv.gz',float_precision='round_trip').set_index('query_index').loc[meta.index]
        for k in names:np.testing.assert_allclose(raw[k][0,:,0],expected[k],atol=2e-15,rtol=0)
    assert len(ref)==len(tab)
    for k,v in tab.items():assert abs(v[:,0].mean()-ref.loc[ref.scenario==k,'ndcg'].item())<2e-14,(k,v[:,0].mean())
    print('verified',key,len(file),len(meta),flush=True)
    return raw,meta
def evaluate(folder,names,factory,keys=('gap','d3','d4')):
    dest=folder.parent/'checks'
    dest.mkdir(exist_ok=True,parents=True)
    samples={};ids={}
    for key in keys:
        samples[key],ids[key]=sample(key,factory,folder,names)
    for tag in [*keys, *(['late'] if 'd3' in keys and 'd4' in keys else [])]:
        res,rep=report(samples,ids,names,['d3','d4'] if tag=='late' else [tag])
        t=pd.DataFrame(res)
        v=pd.DataFrame(rep)
        t.to_csv(dest/f'{tag}.csv',index=False)
        v.to_csv(dest/f'{tag}_masks.csv',index=False)
        print(tag,t[t.scenario=='test_mix'].to_string(index=False),v.assign(win=v.delta>0).groupby('model').win.sum().to_dict(),flush=True)
