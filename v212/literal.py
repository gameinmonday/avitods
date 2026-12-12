"""Refit the six original models with literal equality of token shape strings.

A single representation change. All pair selection, quantization and rules are
kept fixed. No target column is read. Only aggregate outputs and a compact
internal cache of offsets are written, never a submission.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from v209.verify import (ROOT,PROXY,WEIGHTS,F_NAMES,sha,raw_batches,parse,examples,
                         variables,slate_pairs,evidence,correction,arr)
OUT=ROOT/'results_v212'
CACHE=OUT/'offsets.npz'

def raw(split):
    train=split=='train'
    recorded=[];tasks=[];active=[];positions=[];aliases=[]
    for sl,st,row,d,frame in raw_batches(split):
        ctr,price,age,loc=(frame[col].to_numpy(dtype=np.float32) for col in ['pctr','price','item_age_days','location_id'])
        i,j=slate_pairs(row,st)
        priced=(price>0)&(price<1.e12)
        sec=np.abs(age[i]-age[j])*np.float32(86400.)
        possible=priced[i]&priced[j]&(loc[i]==loc[j])
        learn=possible&(sec>0)&(sec<=40)
        score=possible&(sec>90)&(sec<=86400)
        need=np.zeros(len(row),bool)
        need[i[score]]=True;need[j[score]]=True
        if train:need|=np.isin(row,np.unique(row[i[learn]]))
        x=parse(frame.title.to_numpy(),need&priced)
        elig=(x[0][i,0]>0)&(x[0][j,0]>0)
        if train:
            # Replace the hashed field with the direct dictionary ID of the
            # complete sequence. No learning parameters depend on this ID.
            exact=(*x[:2],x[6],*x[3:])
            use=learn&elig
            z,idx,count=examples(exact,st,row,i[use],j[use],x[0][:,0]>0,age,loc,price)
            assert count==0
            recorded.append(z);tasks.append(idx+sl.start)
        use=score&elig
        a,b=i[use],j[use]
        flags=(sec[use]>3600).astype(np.int32)
        f=variables(x,a,b,price,literal=True)
        other=variables(x,a,b,price)
        diff=(f!=other).any(1)
        assert np.all(np.isin(np.flatnonzero((f!=other).any(0)),[31,36]))
        active.append(f)
        positions.append(np.column_stack([a+sl.start,b+sl.start,flags]).astype(np.int32))
        aliases.append(other[:,[31,36]].copy())
    return ((np.concatenate(recorded),np.concatenate(tasks)) if train else (None,None),
            np.concatenate(active),np.concatenate(positions),np.concatenate(aliases))

def fit(x,index):
    from sklearn.linear_model import LogisticRegression
    d=arr('day','train')[index]
    fold=arr('g','train')[index]%2
    old=pd.read_csv(ROOT/'results_v204/coefs.csv',float_precision='round_trip')
    refit=json.loads(WEIGHTS.read_text())
    assert old.columns.tolist()==refit['fields']==F_NAMES
    assert np.bincount(d).tolist()==refit['counts']
    old=np.vstack([old.to_numpy(),np.asarray(refit['weights'])])
    configs=[(d==0)&(fold==1),(d==0)&(fold==0),d==0,d<=1,d<=2,d<=4]
    beta=[]
    info=[]
    for k,take in enumerate(configs):
        m=LogisticRegression(C=.05,max_iter=400,tol=1.e-6).fit(x[take].reshape(-1,48),np.tile([1,0],take.sum()))
        assert m.n_iter_[0]<400
        v=np.r_[m.coef_[0],m.intercept_[0]]
        beta.append(v)
        info.append(dict(fit=k,pairs=int(take.sum()),iterations=int(m.n_iter_[0]),max_abs_change=float(np.max(np.abs(old[k]-v))),
                         l2_change=float(np.linalg.norm(old[k]-v))))
        print(info[-1],flush=True)
    pd.DataFrame(beta,columns=F_NAMES).to_csv(OUT/'coefficients.csv',index=False)
    return old,np.array(beta),info

def predict(split,f,pos,hashed,old,beta):
    train=split=='train'
    i,j,band=pos.T
    idx=np.arange(len(i))
    if train:
        day=arr('day','train')[i]
        fold=arr('g','train')[i]%2
        k=np.where(day==0,fold,np.minimum(day+1,4))
    else:k=np.full(len(i),5)
    # Copy only the needed columns so the 619 MiB matrix need not stay resident.
    ctr,price,age,seen=(arr('X',split)[:,k].copy() for k in (0,1,2,8))
    alter=f[:,[31,36]].copy()
    original=f.copy()
    original[:,[31,36]]=hashed
    n_changed=int((alter!=hashed).any(1).sum())
    def evaluate(mat,coeff,indices,model):
        x=evidence(mat[indices],coeff[model],i[indices],j[indices],band[indices],ctr,price,age)
        return correction(x,seen)
    p=evaluate(f,beta,idx,k)
    ref=evaluate(original,old,idx,k)
    if train:
        compare=np.load(PROXY/'proxy.npy',mmap_mode='r')
        np.testing.assert_array_equal(ref,correction(compare,seen))
        del compare
    else:assert np.sum(ref!=0)==json.loads((ROOT/'results_v209/decision/vs_v201.json').read_text())['proxy_nonzero']
    data={split:p,'old_'+split:ref}
    info=dict(scored_pairs=len(pos),changed_pairs=n_changed,old_rows=int(np.sum(ref!=0)),new_rows=int(np.sum(p!=0)),different_offsets=int(np.sum(p!=ref)))
    if train:
        ix=idx[day==4]
        mask=arr('day','train')==4
        models=np.full(len(ix),2)
        q=evaluate(f,beta,ix,models)[mask]
        cold=np.load(PROXY/'gap.npy',mmap_mode='r')
        old_q=correction(cold,seen[mask])
        np.testing.assert_array_equal(evaluate(original,old,ix,models)[mask],old_q)
        data.update(gap=q,old_gap=old_q)
        info.update(gap_different_offsets=int(np.sum(q!=old_q)))
    print(split,info,flush=True)
    return data,info

def run():
    OUT.mkdir(exist_ok=True,parents=True)
    (x,ix),f,idx,hashed=raw('train')
    old,beta,checks=fit(x,ix)
    del x,ix
    training,train_info=predict('train',f,idx,hashed,old,beta)
    del f,idx,hashed
    _,f,idx,hashed=raw('test')
    test,test_info=predict('test',f,idx,hashed,old,beta)
    np.savez_compressed(CACHE,**training,**test)
    receipt=dict(source={k:sha(ROOT/k) for k in ['v209/verify.py','v212/literal.py','v204/pairs.cpp','v209/refit.py']},
             rule='IDs of the exact full token shape strings, without hashing. Keep the 48 variables and all other settings frozen.',
             refits=checks,train=train_info,test=test_info,coef_sha256=sha(OUT/'coefficients.csv'),offsets_sha256=sha(CACHE))
    (OUT/'refit.json').write_text(json.dumps(receipt,indent=2)+'\n')
if __name__=='__main__':run()
