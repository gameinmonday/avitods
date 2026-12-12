"""Direct tree / neural comparison using exactly the V216 fold membership."""
from v216.seed import Blocks,raw,split,SEEDS,ROOT,digest,write
from v203.check import zscore
from evaluate import PreparedNDCG,group_starts
from types import SimpleNamespace as NS
import numpy as np,pandas as pd,lightgbm as lgb,os,json,gc,time
from pathlib import Path
OUT=ROOT/'results_v229'
CACHE=Path(os.environ.get('AVITO_FAMILY_CACHE','/dev/shm/avito229'))
SEEDS_TREE=[229001,229002,229003]
SPLITS=[('a',0,[0]),('b',0,[0]),('h1',1,[1,4]),('h2',2,[2]),('h3',3,[3,4])]
def fold(d,key,h,tgt):
    if h==0:
        codes=split(d)
        i=int(key=='b')
        train=codes==1-i
        test={0:codes==i}
    else:
        train=d.day<h
        test={t:d.day==t for t in tgt}
    assert not any(np.any(train&mask) for mask in test.values())
    return train&d.positive,test
def features(d,rows):
    return np.column_stack([d.x[rows],np.repeat(d.cat,d.sizes)[rows],d.loc[rows]]).astype('float32')
def prior(x):return .65*x[:,0].astype(float)/32.
def fit(d,key,h,tgt):
    path=OUT/'train'/f'{key}.json'
    if path.exists():
        r=json.loads(path.read_text())
        assert r['source']==digest(Path(__file__))
        for t in tgt:assert r['predictions'][str(t)]==digest(CACHE/f'{key}_{t}.npy')
        return
    fitq,tests=fold(d,key,h,tgt)
    rows=np.flatnonzero(np.repeat(fitq,d.sizes))
    x=features(d,rows)
    y=d.y[rows].astype(float)
    g=d.group[rows]
    start=group_starts(g)
    size=d.sizes[fitq]
    assert len(size)==len(start) and len(rows)==size.sum()
    repeated=np.repeat(np.arange(len(size)),size)
    ideal=PreparedNDCG(g,rows,y).ideal
    assert (ideal>0).all()
    label=y/ideal[repeated]
    mass=np.add.reduceat(label,start)[repeated]
    bias=prior(x)
    def objective(raw,train):
        val=raw+bias
        e=np.exp(val-np.maximum.reduceat(val,start)[repeated])
        p=e/np.add.reduceat(e,start)[repeated]
        return p*mass-label,np.maximum(.00001,2.*p*(1.-p)*mass)
    training=lgb.Dataset(x,label=y,categorical_feature=[96,97])
    models=[]
    tic=time.perf_counter()
    for seed in SEEDS_TREE:
        params=dict(objective=objective,metric='None',learning_rate=.06,num_leaves=18,
            min_data_in_leaf=280,min_sum_hessian_in_leaf=8.,lambda_l2=10.,feature_fraction=.73,seed=seed,
            max_bin=63,verbosity=-1,deterministic=True,force_col_wise=True,num_threads=1)
        models.append(lgb.train(params,training,num_boost_round=120))
        print('fit',key,seed,len(rows),round(time.perf_counter()-tic,1),flush=True)
    stats=dict(train_queries=int(fitq.sum()),train_rows=len(rows),seeds=SEEDS_TREE,predictions={},
         source=digest(Path(__file__)),train_mask_hash=__import__('hashlib').sha256(fitq.tobytes()).hexdigest())
    del x,training
    gc.collect()
    for day,which in tests.items():
        ix=np.flatnonzero(np.repeat(which,d.sizes))
        z=features(d,ix)
        pred=prior(z)+np.mean([m.predict(z,raw_score=True,num_threads=1) for m in models],0)
        assert np.isfinite(pred).all()
        f=CACHE/f'{key}_{day}.npy'
        np.save(f,pred)
        stats['predictions'][str(day)]=digest(f)
        print('predict',key,day,pred.shape,flush=True)
    write(path,stats)

def predict(d,day,h):
    ix=np.flatnonzero(d.day==day)
    n=int(d.sizes[ix].sum())
    x=np.full(n,np.nan)
    for key,k,tgt in SPLITS:
        if k!=h or day not in tgt:continue
        test=fold(d,key,k,tgt)[1][day]
        loc=np.repeat(test[ix],d.sizes[ix])
        assert np.isnan(x[loc]).all()
        x[loc]=np.load(CACHE/f'{key}_{day}.npy')
    assert np.isfinite(x).all()
    return x
def evaluate(d):
    rows=[];values=[];comparisons=[]
    ref=pd.read_csv(ROOT/'results_v225/stack/per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    neural=pd.read_csv(ROOT/'results_v216/sets/seeds.csv',float_precision='round_trip')
    for day,h in [(0,0),(1,1),(2,2),(3,3),(4,3),(4,1)]:
        ix=np.flatnonzero(np.repeat(d.day==day,d.sizes))
        b=NS(sizes=d.sizes[d.day==day],starts=group_starts(d.group[ix]))
        tree=predict(d,day,h)
        net=np.stack([raw(d,seed,day,h) for seed in SEEDS]).astype(float).mean(0)
        mix=.5*zscore(b,tree)+.5*zscore(b,net)
        metric=PreparedNDCG(d.group[ix],np.arange(len(ix)),d.y[ix])
        ok=metric.ideal>0
        y={k:metric.per_query(v)[ok] for k,v in [('tree',tree),('net',net),('blend',mix)]}
        checked=neural[(neural.day==day)&(neural.h==h)&(neural.seed=='all')].solo.item()
        assert abs(checked-y['net'].mean())<1.e-14
        gap=(h==1 and day==4)
        if not gap:
            r=ref.loc[metric.group_ids[ok]]
            assert (r.day==day).all()
            y.update({k:r[k].to_numpy() for k in ['v3','blend99','memory']})
            values.append(y)
        rows.append((str(day) if not gap else 'gap',y))
    for k,data in [('all',values),('late',values[3:])]:
        rows.append((k,{c:np.concatenate([v[c] for v in data]) for c in data[0]}))
    table=[]
    for period,v in rows:
        n=len(v['tree'])
        table.append(dict(period=period,n=n,**{k:x.mean() for k,x in v.items()}))
        for name,base in [('net','tree'),('blend','tree'),('blend','net'),('memory','blend')]:
            if name not in v:continue
            delta=v[name]-v[base]
            comparisons.append(dict(period=period,model=name,ref=base,delta=delta.mean(),wins=int((delta>1e-14).sum()),losses=int((delta< -1e-14).sum())))
    df=pd.DataFrame(table)
    print(df.round(7).to_string(index=False),flush=True)
    df.to_csv(OUT/'families.csv',index=False)
    pd.DataFrame(comparisons).to_csv(OUT/'paired.csv',index=False)
if __name__=='__main__':
    CACHE.mkdir(mode=0o700,parents=True,exist_ok=True)
    OUT.mkdir(exist_ok=True,parents=True)
    d=Blocks('train')
    for key,h,tgt in SPLITS:fit(d,key,h,tgt)
    evaluate(d)
