"""Empirical-Bayes historical ranking priors using only the supplied training prefix."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def arr(folder,name):return np.load(folder/(name+'.npy'),mmap_mode='r')
def save(folder,name,matrix):
    tmp=folder/(name+'.part.npy');np.save(tmp,matrix);tmp.replace(folder/(name+'.npy'))
def grouped(g):
    starts=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
    return starts,np.diff(np.r_[starts,len(g)])
def softmax(g,score):
    offsets,n=grouped(g);e=np.exp(score-np.repeat(np.maximum.reduceat(score,offsets),n));return e/np.repeat(np.add.reduceat(e,offsets),n)
def ideal(g,y):
    starts,size=grouped(g);n=np.add.reduceat((y>0).astype('int32'),starts)
    c=np.add.reduceat((y==3).astype('int32'),starts);d=np.r_[0,np.cumsum(1/np.log2(2+np.arange(10)))]
    return np.repeat(d[np.minimum(n,10)]+2*d[np.minimum(c,10)],size)
def fit_choice(X,g,y,init,penalty,iterations=65):
    starts,num=grouped(g); mass=np.add.reduceat(y,starts)
    total=np.repeat(mass,num)
    def loss(w):
        s=init+X@w.astype('float32');s-=np.repeat(np.maximum.reduceat(s,starts),num)
        e=np.exp(s);nrm=np.add.reduceat(e,starts);p=e/np.repeat(nrm,num)
        value=np.dot(mass,np.log(nrm))-np.dot(s,y)+.5*penalty*np.dot(w,w)
        grad=X.T@(total*p-y).astype('float32')+penalty*w
        return float(value),grad.astype('float64')
    return minimize(loss,np.zeros(X.shape[1]),method='L-BFGS-B',jac=True,options={'ftol':1e-8,'maxiter':iterations}).x.astype('float32')
def proxy_inputs(cache,part,idx):
    # Small smooth baseline for expected gain and expected pCTR; neither uses IDs.
    x=arr(cache,'X_'+part)[idx]; r=arr(cache,'relative_'+part)[idx]; t=arr(cache,'text_'+part)[idx]
    h=arr(cache,'context_'+part)[idx]
    p=x[:,16]; z=x[:,17].clip(-4,5); age=x[:,28]; price=x[:,23]; budget=x[:,14]
    lexical=r[:,0]; char=r[:,2]
    base=np.column_stack([price,price**2, x[:,24].clip(-4,4),age,age**2,x[:,29].clip(-4,4),
            np.log1p(x[:,2]),np.log1p(x[:,1]),budget.clip(-4,4),abs(budget).clip(0,4),
            np.exp(-abs(budget)),np.log1p(x[:,8]),(x[:,8]>0).astype('float32'),x[:,46],
            lexical,char,t[:,11],t[:,20],t[:,3].clip(0,15)/10,t[:,1].clip(0,120)/80,
            h[:,0],h[:,8].clip(0,5),h[:,10].clip(-4,4),age*lexical,price*lexical,
            age*(x[:,3]==27),age*(x[:,3]==10)])
    p_features=np.column_stack([z,p,p**2,z**2,z.clip(0,2),np.log(x[:,0].clip(.0005,1)),z*lexical,
                                  p*char,z*(x[:,19]<.18),z*(x[:,5]>0),h[:,4],h[:,7]])
    return np.nan_to_num(base),np.nan_to_num(p_features),np.nan_to_num(z)
def identity(root,part,idx):
    folder=HERE/('fold2_keys' if root.name=='fold2' else 'keys');folder.mkdir(exist_ok=True)
    name='items_'+part
    if not (folder/(name+'.npy')).exists():
        data=[]
        for df in pd.read_csv(root/'data'/(part+'.csv.gz'),usecols=['item_id'],chunksize=100000):
            data.append(pd.util.hash_pandas_object(df.item_id,index=False).to_numpy())
        save(folder,name,np.concatenate(data))
    return arr(folder,name)[idx]
def reference(cache,part,idx,coef,reg):
    s=np.empty(len(idx),dtype='float32'); u=np.empty_like(s);z=np.empty_like(s)
    for i in range(0,len(idx),60000):
        a,b,v=proxy_inputs(cache,part,idx[i:i+60000])
        s[i:i+len(a)]=a@coef[:a.shape[1]]+b@coef[a.shape[1]:]
        u[i:i+len(a)]=v-a@reg
        z[i:i+len(a)]=v
    return s,u,z
def hash2(a,b):
    # Distinct namespaces are separate arrays. Exact lookup collisions negligible.
    a=np.asarray(a,dtype='uint64');b=np.asarray(b,dtype='uint64')
    return (a*np.uint64(0x9E3779B185EBCA87)) ^ (b*np.uint64(0xC2B2AE3D27D4EB4F))
def signatures(table,term_counts):
    # First content word, ordered prefix and up to two informative words offer
    # broader support than exact text. Rare words get priority only if observed.
    out=np.empty((len(table),5),dtype='uint64'); V=len(term_counts)
    for start in range(0,len(table),60000):
        rows=table[start:start+60000]
        good=(rows>1)&(term_counts[rows]>=3)
        first=np.where(good,rows,0)
        order=np.argsort(np.where(good,np.arange(rows.shape[1]),100),axis=1,kind='stable')
        f=np.take_along_axis(first,order,axis=1)
        order=np.argsort(np.where(good,term_counts[rows],1e9),axis=1,kind='stable')
        rare=np.take_along_axis(first,order,axis=1)
        u=rare[:,0].astype('uint64');v=rare[:,1].astype('uint64')
        lower,upper=np.minimum(u,v),np.maximum(u,v)
        out[start:start+len(rows),0]=f[:,0]
        out[start:start+len(rows),1]=hash2(f[:,0],f[:,1])
        out[start:start+len(rows),2]=u
        out[start:start+len(rows),3]=hash2(lower,upper)
        out[start:start+len(rows),4]=f[:,1]
    return out

def features(root,mode):
    cache=root/'cache';vc=root/'nn_cache';days=arr(cache,'day_train')
    if mode=='valid':
        src=np.flatnonzero(days<3); dst=np.flatnonzero(days>=3);part='train'; start_day=3
    else:
        src=np.arange(len(days)); part='test';dst=np.arange(len(arr(cache,'g_test')))
        start_day=int(arr(cache,'day_test').min())
    g=arr(cache,'g_train')[src]; y=arr(cache,'y_train')[src]
    hi=ideal(g,y)
    active=hi>0
    choose=np.flatnonzero(active)
    gain=np.divide(y,np.maximum(hi,1)).astype('float32')
    A,B,z=proxy_inputs(cache,'train',src[choose]); X=np.column_stack([A,B]);del B
    coef=fit_choice(X,g[choose],gain[choose],np.zeros(len(choose)),20)
    del A,X
    # Continuous source pCTR is denoised independently of any action labels.
    sample=src[::5];A,_,z=proxy_inputs(cache,'train',sample)
    reg=np.linalg.solve(A.T@A+np.eye(A.shape[1])*200,A.T@z).astype('float32')
    del A
    proxy,res,z=reference(cache,'train',src,coef,reg)
    extra_proxy,_,_=reference(cache,part,dst,coef,reg)
    start,lens=grouped(g)
    expected=softmax(g,proxy)*np.repeat(np.add.reduceat(gain,start),lens)
    # Learn combination weights with disjoint queries in three internal folds.
    # All official destinations use only training-prefix evidence.
    folds=(g%3).astype('int8')
    fit_sel=choose
    # Each training row for calibration is tested only against other groups.
    eval_pos=np.arange(len(dst))+len(src)
    q=np.concatenate([arr(vc,'train_query')[src],arr(vc,part+'_query')[dst]])
    t=np.concatenate([arr(vc,'train_title')[src],arr(vc,part+'_title')[dst]])
    cat=np.concatenate([arr(cache,'X_train')[src,3],arr(cache,'X_'+part)[dst,3]]).astype('int32')
    item=np.concatenate([identity(root,'train',src),identity(root,part,dst)])
    term_counts=np.zeros(int((vc/'vocab_size').read_text()),dtype='int64')
    tt=arr(vc,'title_words')
    for ix in np.array_split(src, max(1,len(src)//80000)):
        tokens=tt[arr(vc,'train_title')[ix]].ravel()
        term_counts+=np.bincount(tokens,minlength=len(term_counts))
    title_sig=signatures(tt,term_counts)
    qs=signatures(arr(vc,'query_words'),term_counts)
    def keys():
        yield 'item',item,1.
        yield 'exact_title',t,2.
        yield 'query_item',hash2(q,item),1.
        yield 'query_title',hash2(q,t),1.5
        yield 'category_title_prefix',hash2(cat,title_sig[t,1]),2.5
        yield 'category_rare_pair',hash2(cat,title_sig[t,3]),2.5
        yield 'query_title_anchor',hash2(q,title_sig[t,2]),2.
        yield 'query_title_prefix',hash2(q,title_sig[t,0]),2.
        yield 'anchor_pair',hash2(qs[q,2],title_sig[t,2]),4.
        yield 'semantic_product_pair',hash2(qs[q,3],title_sig[t,3]),2.5
        yield 'category_first_token',hash2(cat,title_sig[t,0]),6.
        yield 'category_rare_token',hash2(cat,title_sig[t,2]),6.
    mats=[];outs=[]; names=[]
    dim=len(src);mature=(days[src] <= start_day-2)
    for name,key,prior in keys():
        codes=pd.factorize(key,sort=False)[0].astype('int32');n=int(codes.max())+1
        source=codes[:dim];dest=codes[dim:]
        # keep Bincount vectors per key, reusing one fit split at a time
        def stats(mask,labelmask,idx):
            ids=source[mask]
            cnt=np.bincount(ids,minlength=n)[idx].astype('float32')
            avgz=np.bincount(ids,weights=z[mask],minlength=n)[idx].astype('float32')
            avgr=np.bincount(ids,weights=res[mask],minlength=n)[idx].astype('float32')
            li=source[labelmask]
            obs=np.bincount(li,weights=gain[labelmask],minlength=n)[idx]
            exp=np.bincount(li,weights=expected[labelmask],minlength=n)[idx]
            bayes=np.log((prior+obs)/(prior+exp)).clip(-2,2)
            return np.column_stack([np.log1p(cnt),avgz/(3+cnt),avgr/(3+cnt),bayes]).astype('float32')
        train=np.empty((len(fit_sel),4),dtype='float32')
        for f in range(3):
            off=folds!=f;sel=folds[fit_sel]==f
            train[sel]=stats(off,off,source[fit_sel[sel]])
        test=stats(np.ones(dim,dtype=bool),mature,dest)
        print(name,'coverage',round(float((test[:,0]>0).mean()),4),flush=True)
        mats.append(train);outs.append(test);names.extend(name+'_'+j for j in ('count','mean_z','resid_z','bayes'))
    A=np.column_stack(mats);mats.clear();T=np.column_stack(outs);outs.clear()
    # Coefficients estimate improvements over a pre-existing query score.
    weights=fit_choice(A,g[choose],gain[choose],proxy[choose].astype('float64'),90,70)
    corr=T@weights
    save(HERE,'correction_'+mode,corr);save(HERE,'proxy_'+mode,extra_proxy)
    # Expose independent continuous and supervised components for audit.
    sup=np.array([i for i,n in enumerate(names) if n.endswith('_bayes')])
    save(HERE,'action_'+mode,T[:,sup]@weights[sup])
    (HERE/('weights_'+mode+'.json')).write_text(json.dumps(dict(zip(names,map(float,weights)))))
    print('adjustment sd',float(np.std(corr)),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['valid','early','test'])
    args=parser.parse_args();features(ROOT/'fold2' if args.mode=='early' else ROOT,args.mode)
