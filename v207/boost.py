"""Estimate attraction of a collection as a whole with a groupwise multinomial score."""
import lightgbm as lgb
from v207.groups import BASE,OUT,MODES,Blocks,ROOT,np,block,write,digest
import time,os,json,sys,gc
LEARN=OUT.parent/'fit'
SEEDS=[207101,207102,207103]
TGT={1:[1,4],2:[2],3:[3,4]}
def data(days,d,mode):
    blocks=[block(d,day,mode,True) for day in days]
    return {k:np.concatenate([b[k] for b in blocks]) for k in ['data','offset','size','label']}
def fit(x,seed):
    size=x['size'];starts=np.r_[0,np.cumsum(size[:-1])]
    g=np.repeat(np.arange(len(size)),size)
    label=x['label']
    total=np.add.reduceat(label,starts)[g]
    def objective(raw,train):
        val=raw+x['offset']
        weights=np.exp(val-np.maximum.reduceat(val,starts)[g])
        p=weights/np.add.reduceat(weights,starts)[g]
        grad=p*total-label
        hessian=np.maximum(.0001,2*p*(1-p)*total)
        return grad,hessian
    pack=lgb.Dataset(x['data'],label=label)
    param=dict(objective=objective,metric='None',boosting_type='gbdt',learning_rate=.065,num_leaves=12,
            min_data_in_leaf=200,min_sum_hessian_in_leaf=8.,lambda_l2=10.,feature_fraction=.66,seed=seed,
            max_bin=63,verbosity=-1,deterministic=True,force_col_wise=True,num_threads=1)
    model=lgb.train(param,pack,num_boost_round=110)
    return model
def spec(mode,h):
    return dict(mode=mode,h=h,seeds=SEEDS,src={f:digest(ROOT/f) for f in ['v207/boost.py','v207/groups.py','v203/data.py','v190/tokens.py']})
def run(d,mode,h):
    key=f'{mode}_{h}'
    info=spec(mode,h)
    dest=LEARN/f'{key}.json'
    if dest.exists():
        for day in TGT[h]:get(mode,h,day)
        return
    tic=time.perf_counter()
    x=data(range(h),d,mode)
    meta=dict(inputs=info,training=len(x['size']),alternatives=len(x['label']),features=x['data'].shape[1],out={})
    print('training',key,meta['training'],meta['alternatives'],flush=True)
    models=[]
    for seed in SEEDS:
        models.append(fit(x,seed))
        print('fit',key,seed,round(time.perf_counter()-tic,1),flush=True)
    del x
    gc.collect()
    for day in TGT[h]:
        m=block(d,day,mode,False)
        pred=np.stack([model.predict(m['data'],raw_score=True,num_threads=1) for model in models],1)
        n=m['code']
        # Log mass predicted for this nest. The reference mass will be calculated
        # by summing the individually-scored alternatives within the same nest.
        s=pred+m['offset'][:,None]
        path=BASE/f'{key}_{day}.npz'
        np.savez(path,code=n,s=s.astype('float32'))
        meta['out'][str(day)]=dict(sha=digest(path),rows=len(n),nests=len(s),displays=len(m['size']),multi=int((m['size']>1).sum()),median=int(np.median(m['size'])))
        print('predicted',key,day,meta['out'][str(day)],flush=True)
        del m,pred,s,n
    write(dest,meta)
def get(mode,h,day):
    k=f'{mode}_{h}'
    path=BASE/f'{k}_{day}.npz'
    rec=json.loads((LEARN/f'{k}.json').read_text())
    assert spec(mode,h)==rec['inputs'] and rec['out'][str(day)]['sha']==digest(path)
    with np.load(path) as a:return a['code'],a['s'].astype(float)
if __name__=='__main__':
    BASE.mkdir(parents=True,exist_ok=True,mode=0o700)
    LEARN.mkdir(parents=True,exist_ok=True)
    d=Blocks('train')
    for mode in sys.argv[1:] or ['row',*MODES]:
        for h in TGT:run(d,mode,h)
