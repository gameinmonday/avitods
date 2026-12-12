"""Rebuild V240 demand directly from the raw CSVs and continuous V225 scores."""
from pathlib import Path
from types import SimpleNamespace as NS
from functools import lru_cache
import argparse, csv, gzip, hashlib, io, json, math, time
import numpy as np
import pandas as pd
from v190.tokens import encode as tokenize,encode_token
from v240.build import ROOT,ROW,compile_engine,generate,sha,memory
from v240.rules import changes,order

DEST=ROOT/'results_v240/test'
SIZE={'train':3241272,'test':979632}
INPUT=['search_id','item_id','day','pctr','price','item_age_days','category','location_id','query','title']
def blocks(part):
    needed=INPUT+(['user_item_views_7d'] if part=='test' else [])
    spec={k:str for k in ('search_id','item_id','query','title')}
    nums={k:np.float32 for k in needed if k not in spec}
    extra=None
    for df in pd.read_csv(ROOT/f'data/{part}.csv.gz',usecols=needed,keep_default_na=False,
                na_values={k:[''] for k in nums},dtype={**spec,**nums},chunksize=60000):
        if extra is not None:df=pd.concat((extra,df),ignore_index=True)
        same=df.search_id==df.search_id.iloc[-1]
        split=len(df)-int(same.sum())
        assert split>0 and same.iloc[split:].all()
        extra=df.iloc[split:].copy()
        yield df.iloc[:split]
    if extra is not None:yield extra
def raw_rows(part,engine,vocab):
    size=SIZE[part]
    data=np.zeros(size,dtype=ROW)
    test=part=='test'
    offset=0
    prev=''
    if test:
        starts=[]
        views=np.empty(size,np.float32)
    for frame in blocks(part):
        n=len(frame)
        sl=slice(offset,offset+n)
        item=data[sl]
        search=frame.search_id.to_numpy()
        ids=frame.item_id.to_numpy()
        assert prev<search[0] and np.all(search[1:]>=search[:-1])
        same=search[1:]==search[:-1]
        assert np.all(ids[1:][same]>ids[:-1][same])
        prev=search[-1]
        group=np.r_[0,np.flatnonzero(~same)+1]
        counts=np.diff(np.r_[group,n])
        item['id']=pd.util.hash_pandas_object(frame.item_id,index=False).to_numpy()
        query=frame['query'].to_numpy()
        assert np.all(query[1:][same]==query[:-1][same])
        keys=np.array([vocab.setdefault(q,len(vocab)) for q in query[group]],dtype=np.uint32)
        item['query']=np.repeat(keys,counts)
        item['category']=frame.category.to_numpy()
        item['day']=frame.day.to_numpy()
        item['location']=frame.location_id.to_numpy()
        item['price']=np.nan_to_num(frame.price.to_numpy(),nan=0.)
        item['age']=np.maximum(0.,np.nan_to_num(frame.item_age_days.to_numpy(),nan=0.))
        p=np.clip(np.nan_to_num(frame.pctr.to_numpy().astype(float),nan=.01),.001,.999)
        logits=np.log(p/(1-p))
        item['click']=logits
        item['relative']=logits-np.repeat(np.add.reduceat(logits,group)/counts,counts)
        lookup,titles=pd.factorize(frame.title,sort=False)
        matrix=np.zeros((len(titles),14,3),np.int32)
        for i,title in enumerate(titles):
            tokens=tokenize(title,14)
            matrix[i,:len(tokens)]=tokens
        words=matrix[lookup]
        engine.encode(item.ctypes.data,words.ctypes.data,n)
        if test:
            views[sl]=frame.user_item_views_7d.to_numpy()
            starts.append(group+offset)
        offset+=n
    assert offset==size
    if not test:return data
    starts=np.concatenate(starts)
    n=np.diff(np.r_[starts,size])
    assert len(n)==29368 and (n>0).all()
    group=np.repeat(np.arange(len(n),dtype=np.int32),n)
    positions=np.arange(size,dtype=np.int32)-np.repeat(starts.astype(np.int32),n)
    b=NS(starts=starts,sizes=n,d=NS(group=group,item=positions,name='test',rows=np.arange(size)))
    return data,b,views
def raw_model(check_research=False):
    """No label column, prediction arrays, precomputed feature or identity caches."""
    engine=compile_engine()
    vocab={}
    train=raw_rows('train',engine,vocab)
    target,b,view=raw_rows('test',engine,vocab)
    assert train['day'].max()<target['day'].min()
    tokenize.cache_clear()
    encode_token.cache_clear()
    peers,counts=generate(engine,train,target,'test')
    assert len(counts)==1
    a=np.zeros((len(target),9),np.float32)
    a[:,1]=target['price']
    a[:,8]=view
    days=target['day'].copy()
    del train,target
    if check_research:
        from v240.build import read,raw
        expected=read('test')
        np.testing.assert_array_equal(raw('g','test'),b.d.group)
        np.testing.assert_array_equal(raw('item','test'),b.d.item)
        data=raw('X','test')
        for j in [1,8]:np.testing.assert_array_equal(data[:,j],a[:,j])
        for j in range(peers.shape[1]):np.testing.assert_array_equal(peers[:,j],expected[:,j])
    return b,a,peers,days,counts[0]
def apply(b,s,a,peers):
    from v180.context import ordered
    delta=changes(a,peers)['demand']
    ranks=order(b,s,dict(demand=delta))['demand']
    return ordered(b,s,ranks),delta,ranks
def prepare(b,s,check_research=False):
    raw,a,peers,day,n=raw_model(check_research)
    if b is not None:
        np.testing.assert_array_equal(raw.starts,b.starts)
        np.testing.assert_array_equal(raw.sizes,b.sizes)
        np.testing.assert_array_equal(raw.d.group,b.d.group)
        np.testing.assert_array_equal(raw.d.item,b.d.item)
    else:b=raw
    assert s.shape==(len(peers),) and np.isfinite(s).all()
    pred,delta,ranks=apply(b,s,a,peers)
    return pred,NS(b=b,days=day,n=n,discount=delta,ranks=ranks,dtype=peers.dtype.name)
def test(b,s):
    """Return scores for b in raw test order given the frozen V225 vector s."""
    return prepare(b,s)[0]
def audit(s,result,aux):
    counts=dict(queries=0,positions=0,leaders=0,sets=0)
    by_day={}
    old=s.tolist()
    new=result.tolist()
    change=aux.discount.tolist()
    ranks=aux.ranks.tolist()
    for lo,n in zip(aux.b.starts.tolist(),aux.b.sizes.tolist()):
        ix=list(range(lo,lo+n))
        base=sorted(ix,key=lambda i:(-old[i],i))
        actual=sorted(ix,key=lambda i:(-new[i],i))
        target=base[:1]+sorted(base[1:10],key=lambda i:(-(old[i]+change[i]),i))+base[10:]
        assert actual==target and target[0]==base[0] and target[10:]==base[10:]
        prev=math.inf
        for j,(i,k) in enumerate(zip(target,base)):
            assert ranks[i]==-j
            v=old[k]
            if v>=prev:v=math.nextafter(prev,-math.inf)
            assert v==new[i]
            prev=v
        counts['queries']+=int(target[:10]!=base[:10])
        counts['positions']+=sum(i!=j for i,j in zip(target[:10],base[:10]))
        counts['leaders']+=int(target[0]!=base[0])
        counts['sets']+=int(set(target[:10])!=set(base[:10]))
        day=str(int(aux.days[lo]))
        t=by_day.setdefault(day,dict(total=0,changed=0))
        t['total']+=1
        t['changed']+=int(target[:10]!=base[:10])
    assert counts['leaders']==counts['sets']==0
    return dict(counts=counts,days=by_day,reference_listings=aux.n,
                promoted=int((aux.discount>0).sum()),demoted=int((aux.discount<0).sum()),
                rows=len(s),displays=len(aux.b.starts),changed_scores=int((s!=result).sum()))
def main(check_research):
    start=time.perf_counter()
    folder=ROOT/'results_v225/decision/memory'
    s=np.load(folder/'scores.npy')
    meta=json.loads((folder/'export.json').read_text())
    assert sha(folder/'scores.npy')==meta['score_vector_sha256']
    result,aux=prepare(None,s,check_research)
    records=audit(s,result,aux)
    DEST.mkdir(exist_ok=True,parents=True)
    np.save(DEST/'scores.npy',result)
    np.save(DEST/'directions.npy',np.rint(aux.discount*10).astype(np.int8))
    files=['v190/tokens.py','v240/peers.cpp','v240/build.py','v240/rules.py','v240/predict.py','v180/context.py']
    records.update(prior=meta['score_vector_sha256'],sha256=sha(DEST/'scores.npy'),directions_sha256=sha(DEST/'directions.npy'),
            source={p:sha(ROOT/p) for p in files},compared_all_peer_features=check_research)
    (DEST/'review.json').write_text(json.dumps(records,indent=2)+'\n')
    print(records,round(time.perf_counter()-start,1),'sec peak MiB',memory(),flush=True)
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--check-research',action='store_true')
    main(args.parse_args().check_research)
