"""Three tree methods on exactly the normalized and native pCTR fields of V253."""
import os,sys,time,json,gc
from pathlib import Path
import numpy as np
from v243.fit import parts,split,Blocks,ROOT,digest,write
from v252.warp import read,COLS
from evaluate import PreparedNDCG,group_starts

CACHE=Path(os.environ.get('AVITO_264','/dev/shm/avito264'))
OUT=ROOT/'results_v264/train'
SEEDS=[264101,264102,264103]
TAGS=['a','b','h1','h2','h3']
ALGS=['xgb','cat','lgb']
ROUNDS=150


def matrix(d,extra,ix):
    n=len(ix)
    m=np.empty((n,96+len(COLS)+2),np.float32)
    m[:,:96]=d.x[ix]
    m[:,96:96+len(COLS)]=extra[ix]
    m[:,-2]=d.cat[d.group[ix]]
    m[:,-1]=d.loc[ix]
    return m


def prior(x):
    return (.65/64.)*(x[:,0]+x[:,96])


def fit(alg,seed,x,y,q,ideal):
    sizes=np.diff(np.r_[group_starts(q),len(q)])
    assert np.all(ideal>0)
    label=y/np.repeat(ideal,sizes)
    if alg=='xgb':
        import xgboost as xgb
        params=dict(objective='rank:ndcg',eval_metric='ndcg@10',ndcg_exp_gain=False,
                    lambdarank_pair_method='topk',lambdarank_num_pair_per_sample=12,
                    tree_method='hist',max_bin=96,eta=.058,max_depth=5,min_child_weight=12,
                    reg_lambda=12.,colsample_bytree=.72,subsample=.9,seed=seed,nthread=1,
                    device='cpu',verbosity=0)
        data=xgb.QuantileDMatrix(x,label=y,qid=q,max_bin=96,base_margin=prior(x),nthread=1)
        tree=xgb.train(params,data,num_boost_round=ROUNDS)
        def pred(z):
            return tree.inplace_predict(z,base_margin=prior(z),predict_type='margin')
        version=xgb.__version__
    elif alg=='lgb':
        import lightgbm as lgb
        params=dict(objective='lambdarank',metric='None',label_gain=[0,1,2,3],learning_rate=.058,
                    lambdarank_truncation_level=13,num_leaves=22,min_data_in_leaf=200,
                    min_sum_hessian_in_leaf=8.,lambda_l2=12.,feature_fraction=.72,
                    bagging_fraction=.9,bagging_freq=1,max_bin=96,seed=seed,num_threads=1,
                    verbosity=-1,deterministic=True,force_col_wise=True)
        data=lgb.Dataset(x,label=y,group=sizes,init_score=prior(x))
        tree=lgb.train(params,data,num_boost_round=ROUNDS)
        def pred(z):
            return tree.predict(z,num_threads=1)+prior(z)
        version=lgb.__version__
    elif alg=='cat':
        import catboost as cat
        params=dict(loss_function='QuerySoftMax',depth=6,border_count=96,learning_rate=.058,
                    iterations=ROUNDS,l2_leaf_reg=12.,rsm=.72,random_seed=seed,thread_count=1,
                    task_type='CPU',allow_writing_files=False,verbose=False)
        data=cat.Pool(x,label=label,group_id=q,baseline=prior(x),thread_count=1)
        tree=cat.CatBoostRanker(**params).fit(data)
        def pred(z):
            return tree.predict(z,thread_count=1)+prior(z)
        version=cat.__version__
    else:raise ValueError(alg)
    return pred,params,version


def run(d,extra,alg,tag):
    name=f'{alg}_{tag}'
    meta=OUT/f'{name}.json'
    spec=dict(alg=alg,tag=tag,rounds=ROUNDS,seeds=SEEDS,cols=COLS,source={p:digest(ROOT/p) for p in [
        'v264/train.py','v252/warp.py','v203/data.py','v216/seed.py','v243/fit.py']})
    if meta.exists():
        r=json.loads(meta.read_text())
        assert r['params']==spec
        if all((CACHE/f).exists() and digest(CACHE/f)==h for f,h in r['hashes'].items()):
            print('reused',name,flush=True)
            return
    train,tests=parts(d,tag)
    train &= d.positive
    rows=np.flatnonzero(np.repeat(train,d.sizes))
    x=matrix(d,extra,rows)
    y=d.y[rows].astype(np.float32)
    q=d.group[rows].astype(np.int32)
    ndcg=PreparedNDCG(q,rows,y)
    assert (ndcg.ideal>0).all()
    if tag=='h5':
        data=Blocks('test')
        alt=read('test')
        tests={'test':np.ones(len(data.day),bool)}
    else:data,alt=d,extra
    subsets={k:np.flatnonzero(np.repeat(v,data.sizes)) for k,v in tests.items()}
    result={k:np.empty((len(SEEDS),len(ix)),np.float32) for k,ix in subsets.items()}
    rec=dict(params=spec,rows=len(x),queries=int(train.sum()),hashes={},settings=[],in_sample=[])
    print('start',name,len(x),x.shape[1],flush=True)
    for t,seed in enumerate(SEEDS):
        tic=time.perf_counter()
        pred,pars,version=fit(alg,seed,x,y,q,ndcg.ideal)
        rec['package_version']=version
        rec['settings'].append(pars)
        rec['in_sample'].append(float(ndcg.mean(pred(x))))
        for k,ix in subsets.items():
            dest=result[k][t]
            for j in range(0,len(ix),60000):
                sl=slice(j,j+60000)
                dest[sl]=pred(matrix(data,alt,ix[sl]))
            assert np.isfinite(dest).all()
        del pred
        gc.collect()
        print(name,seed,round(time.perf_counter()-tic,2),round(rec['in_sample'][-1],6),flush=True)
    for k,value in result.items():
        path=CACHE/f'{name}_{k}.npy'
        np.save(path,value)
        rec['hashes'][path.name]=digest(path)
    write(meta,rec)


def load(d,alg,day,h):
    def file(tag):
        key=f'{alg}_{tag}'
        r=json.loads((OUT/f'{key}.json').read_text())
        x=CACHE/f'{key}_{day}.npy'
        assert digest(x)==r['hashes'][x.name]
        return np.load(x)
    if h==0:
        codes=split(d)
        mask=d.day==0
        fold=np.repeat(codes[mask],d.sizes[mask])
        y=np.empty((len(SEEDS),len(fold)),np.float32)
        for k,t in enumerate(['a','b']):
            y[:,fold==k]=file(t)
        return y
    return file(f'h{h}')


if __name__=='__main__':
    CACHE.mkdir(exist_ok=True,mode=0o700,parents=True)
    data=Blocks('train')
    extra=read('train')
    for tag in sys.argv[2:] or TAGS:
        for alg in sys.argv[1].split(','):
            run(data,extra,alg,tag)
