"""Model comparison on the co-posting proxy only. No ranking labels enter this script."""
from v217.collect import BASE,OUT,ROOT,get,np,pd,cache,write,digest,json,D
from sklearn.metrics import roc_auc_score,log_loss
import torch,time,lightgbm as lgb
from torch import nn
from torch.nn import functional as F
from scipy.special import expit
from evaluate import group_starts
SEEDS=[217101,217102,217103]
NAMES=['logistic','boost','neural','average','median']
def neural(x,test,seed):
    torch.manual_seed(seed)
    norm=x.reshape(-1,D)
    m=norm.mean(0,dtype=np.float64).astype('float32')
    s=norm.std(0,dtype=np.float64).astype('float32').clip(.1)
    net=nn.Sequential(nn.Linear(D,48),nn.LayerNorm(48),nn.SiLU(),nn.Dropout(.12),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.08)
    data=torch.from_numpy(((x-m)/s).clip(-5.,5.))
    eval_x=torch.from_numpy(((test-m)/s).clip(-5.,5.))
    snapshots=[]
    for epoch in range(9):
        net.train()
        optimizer.param_groups[0]['lr']=.002 if epoch<5 else .0007
        for ix in torch.randperm(len(x)).split(512):
            scores=net(data[ix]).squeeze(-1)
            p,n=scores.unbind(1)
            loss=(.5*(F.softplus(-p)+F.softplus(n))+.20*F.softplus(n-p)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch>=6:
            net.eval()
            with torch.no_grad():snapshots.append(torch.cat([net(t) for t in eval_x.split(8192)]).ravel().numpy())
    return np.mean(snapshots,axis=0,dtype=np.float64)
def boost(x,test,seed):
    flat=x.reshape(-1,D)
    pack=lgb.Dataset(flat,label=np.tile([1,0],len(x)))
    conf=dict(objective='binary',learning_rate=.06,num_leaves=15,min_data_in_leaf=120,feature_fraction=.8,bagging_fraction=.9,
        bagging_freq=1,max_bin=64,lambda_l2=10,seed=seed,verbosity=-1,deterministic=True,force_col_wise=True,num_threads=1)
    model=lgb.train(conf,pack,num_boost_round=125)
    return model.predict(test,num_threads=1,raw_score=True)
def ensemble(x,test,beta):
    values=np.empty((len(test),len(NAMES)),dtype=np.float64)
    values[:,0]=test.astype(float)@beta[:-1]+beta[-1]
    for j,f in enumerate((boost,neural),1):
        values[:,j]=np.mean([f(x,test,s) for s in SEEDS],axis=0)
    values[:,3]=values[:,:3].mean(1)
    values[:,4]=np.median(values[:,:3],axis=1)
    assert np.isfinite(values).all()
    return values
def evaluate():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    db=get()
    beta=pd.read_csv(ROOT/'results_v204/coefs.csv',float_precision='round_trip').to_numpy()
    day=cache('day')[group_starts(cache('g'))]
    g=db['g'];d=day[g]
    cross=db['pairs'][:,0];during=day[cross]
    fit=[(d==0)&(g%2==1),(d==0)&(g%2==0),d==0,d<2,d<3]
    pred=np.full((len(cross),len(NAMES)),np.nan)
    cold=np.full((int((during==4).sum()),len(NAMES)),np.nan)
    test=np.where(d==0,g%2,np.minimum(d+1,4))
    assignment=np.where(during==0,cross%2,np.minimum(during+1,4))
    diagnostics=[]
    for k,train in enumerate(fit):
        tic=time.perf_counter()
        assert not np.any(train&(test==k))
        z=db['z'][assignment==k]
        x=db['x'][train]
        hold=db['x'][test==k].reshape(-1,D)
        arg=[hold,z]+([db['z'][during==4]] if k==2 else [])
        results=ensemble(x,np.concatenate(arg),beta[k])
        a=results[:len(hold)]
        b=results[len(hold):len(hold)+len(z)]
        pred[assignment==k]=b
        if k==2:cold[:]=results[-len(cold):]
        y=np.tile([1,0],len(a)//2)
        for j,name in enumerate(NAMES):
            raw=a[:,j]
            diagnostics.append(dict(fold=k,ranker=name,n_train=len(x),n_eval=len(hold)//2,auc=roc_auc_score(y,raw),loss=log_loss(y,expit(raw)),
                paired=np.mean(raw[::2]>raw[1::2])+.5*np.mean(raw[::2]==raw[1::2]),target_pairs=len(b),above0=int((b[:,j]>=-.025).sum()),above15=int((b[:,j]>=1.475).sum())))
        print(k,'train',len(x),'seconds',round(time.perf_counter()-tic,1),'auc',[round(i['auc'],4) for i in diagnostics[-5:]],flush=True)
    folder=OUT/'learn';folder.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(diagnostics).to_csv(folder/'holdout.csv',index=False)
    info=dict(seeds=SEEDS,names=NAMES,source=digest(ROOT/'v217/fit.py'),data=digest(OUT/'inputs.json'),arrays={})
    for key,v in [('train',pred),('gap',cold)]:
        assert np.isfinite(v).all()
        file=BASE/f'{key}.npy'
        np.save(file,v)
        info['arrays'][key]=digest(file)
    write(folder/'design.json',info)
if __name__=='__main__':evaluate()
