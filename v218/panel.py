"""Reconstruct paired OOF and unlabeled test slates. Per-search data never leave memory."""
from pathlib import Path
from types import SimpleNamespace as NS
import json,re,base64,zlib,hashlib,resource,gc
import numpy as np
import pandas as pd
from evaluate import PreparedNDCG,group_starts,blend_scores
from v8.data import _d3_folds
from v9.fusion import tiny_scores
from v186.context import current,dataset
from v203.check import reference
from v209.combine import execute

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v218'
OUT.mkdir(exist_ok=True,parents=True)
REFS=['v201','v183','blend99']
D=1./np.log2(2.+np.arange(10))
def read(part,key):
    return np.load(ROOT/f'cache/{key}_{part}.npy',mmap_mode='r')
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def history(part):
    # For post-deployment diagnostics only. Recurrence within a date can include subsequent
    # impressions. It is never available to a scoring function.
    day=read(part,'day');g=read(part,'g')
    starts=group_starts(g)
    np.testing.assert_array_equal(g[starts],np.arange(len(starts)))
    text=[];items=[]
    first=np.zeros(len(g),bool);first[starts]=True
    for f in pd.read_csv(ROOT/f'data/{part}.csv.gz',usecols=['query','item_id'],dtype=str,keep_default_na=False,chunksize=100000):
        q=f.loc[first[f.index],'query'].map(lambda x:' '.join(re.findall(r'[а-яa-z0-9]+',x.lower().replace('ё','е'))))
        text.append(pd.util.hash_pandas_object(q,index=False).to_numpy())
        items.append(pd.util.hash_pandas_object(f.item_id,index=False).to_numpy())
    text=np.concatenate(text);items=np.concatenate(items)
    assert len(text)==len(starts) and len(items)==len(g)
    return text,items

def blend(d):
    day=int(d.name)
    if day<2:
        path=ROOT/f'results_all_days/input/day{day}'
        np.testing.assert_array_equal(d.rows,np.load(path/'rows.npy'))
        s=np.load(path/'v3.npy')
    elif day==2:s=np.load(ROOT/'v3/final_early.npy')
    elif day==3:
        fold=_d3_folds(ROOT,d.group)
        s=np.empty(len(d.rows))
        for f in range(5):
            take=fold==f
            s[take]=np.load(ROOT/f'v3/selection/shortlist/inc_fold{f}.npy',mmap_mode='r')[take]
    else:
        valid=np.flatnonzero(read('train','day')>=3)
        idx=np.searchsorted(valid,d.rows)
        np.testing.assert_array_equal(valid[idx],d.rows)
        s=np.load(ROOT/'v3/final_valid.npy',mmap_mode='r')[idx]
    return blend_scores(d.group,s,tiny_scores(d),.01)

def test_scores():
    g=read('test','g')
    starts=group_starts(g);sizes=np.diff(np.r_[starts,len(g)])
    b=NS(starts=starts,sizes=sizes,d=NS(group=g,item=read('test','item'),rows=np.arange(len(g)),name='test'))
    predictions={}
    for k,name in [('v201','follow'),('v183','expensive'),('v209','joint')]:
        path=ROOT/f'results_{k}/decision/{name}'
        assert sha(path/'scores.npy')==json.loads((path/'export.json').read_text())['score_vector_sha256']
        predictions[k]=np.load(path/'scores.npy')
    path=ROOT/'results_v7/fixed01/submission-top10.txt'
    assert sha(path)=='c03684a4ae90b6f76c7d7a56952111160c80d0d48d613e6b017711d115838ec0'
    head,fingerprint,body=path.read_text().splitlines()
    assert head=='BOOTCAMP-TOP10-1' and fingerprint==json.loads((ROOT/'results_v209/decision/joint/export.json').read_text())['test_fingerprint']
    assert sizes.max()<=256
    off=np.frombuffer(zlib.decompress(base64.b64decode(body)),dtype='u1').astype(int)
    width=np.minimum(10,sizes)
    assert len(off)==width.sum()
    target=np.repeat(starts,width)+off
    assert np.unique(target).size==len(target) and np.all(off<np.repeat(sizes,width))
    rank=np.arange(len(off))-np.repeat(np.cumsum(width)-width,width)
    s=np.full(len(g),-100.)
    s[target]=-rank
    predictions['blend99']=s
    return b,read('test','X'),predictions

def train_scores(day):
    b,a,z=dataset(day)
    v183=current(b,a,z)[0]
    v201=reference(b,a,v183)
    v209=execute(b,a,v201)['joint']
    return b,a,dict(v209=v209,v201=v201,v183=v183,blend99=blend(b.d))

def measure(b,a,pred,phrases,item_ids,library,table=None):
    g=b.d.group
    is_test=table is None
    part='test' if is_test else 'train'
    day=read(part,'day')[b.d.rows[b.starts]]
    st=b.starts;n=b.sizes
    rank=np.arange(len(g))-np.repeat(st,n)
    np.testing.assert_array_equal(rank,b.d.item)
    top=rank<10
    q=np.repeat(np.arange(len(st)),n)
    qid=g[st]
    text=phrases[qid];item=item_ids[b.d.rows]
    item_old=np.isin(item,library[1])
    phrase_old=np.isin(text,library[0])
    def at(v):return np.add.reduceat(v,st)
    def high(v):return np.maximum.reduceat(v,st)
    def low(v):return np.minimum.reduceat(v,st)
    repeated=np.zeros(len(g),bool)
    for k in np.unique(day):
        rows=np.flatnonzero(np.repeat(day==k,n))
        repeated[rows]=pd.Index(item[rows]).duplicated(keep=False)
    mixed=np.zeros(len(n),bool)
    for col in (9,12,13):
        v=np.nan_to_num(a[:,col],nan=-1e9)
        mixed|=low(v)!=high(v)
    cat_hrs=low(np.nan_to_num(a[:,12],nan=np.inf))
    cat_hrs=np.where(high(a[:,9])>0,cat_hrs,np.inf)
    item_hrs=low(np.where((a[:,8]>0)&np.isfinite(a[:,10]),a[:,10],np.inf))
    frame=pd.DataFrame(dict(day=day,category=a[st,3].astype(int),phrase=text,seen_phrase=phrase_old,
                seen_share=at(item_old)/n,return_rate=at(repeated)/n,size=n,history=a[st,6]>0,known=a[st,5]>0,
                mixed=mixed,category_age=cat_hrs,item_age=item_hrs,seen=high(a[:,8])>0,item_lag_missing=high((a[:,8]>0)&~np.isfinite(a[:,10])),views=a[st,7],
                category_known=high(a[:,9])>0,budget=at(a[:,13]>0)/n,
                best_pctr=high(a[:,0]),mean_pctr=at(a[:,0])/n,
                fresh=at(a[:,2]<=2)/n,has_price=at(a[:,1]>0)/n))
    frame['phrase_count']=frame.groupby(['day','phrase']).day.transform('size')
    if not is_test:
        m=PreparedNDCG(g,b.d.item,b.d.y)
        ok=m.ideal>0
        frame['eligible']=ok
        frame['n_contacts']=at(b.d.y==3)
        ref=table.loc[qid[ok]]
        np.testing.assert_array_equal(ref.day,day[ok])
        np.testing.assert_array_equal(ref.n_contacts,frame.n_contacts.to_numpy()[ok])
        frame['component']=table.component.reindex(qid).to_numpy()
        frame['odds']=table.pooled_odds.reindex(qid).to_numpy()
        assert frame.loc[ok,['component','odds']].notna().all().all()
    for k in ['v209',*REFS]:
        s=pred[k]
        order=np.lexsort((b.d.item,-s,g))
        leader=order[st]
        if k=='v209':
            after=order.copy()
            inv=np.empty_like(order);inv[order]=rank
            discount=np.where(inv<10,1./np.log2(2.+inv),0.)
            frame['anchor']=item[leader]
            frame['seen_leader']=item_old[leader]
            frame['leader_repeat']=repeated[leader]
        else:
            new_rank=inv[order[top]]
            lost=np.zeros((len(st),10))
            lost[q[top],rank[top]]=np.maximum(0.,D[rank[top]]-discount[order[top]])
            # For binary targets on a prefix of k largest discount losses, the exact worst
            # NDCG difference is its sum / IDCG(k). General 0/1/3 labels are nested
            # nonnegative sums of binary levels. Their ratio cannot exceed that maximum.
            opp=np.max(np.cumsum(np.sort(lost)[:,::-1],axis=1)/np.cumsum(D),axis=1)
            change=at(top&(after!=order))
            assert np.array_equal(change>0,opp>1.e-14)
            frame[k+'_risk']=opp
            frame[k+'_positions']=change
            frame[k+'_first']=leader!=after[st]
            flag=np.zeros(len(g),bool);flag[top]=new_rank>=10
            frame[k+'_set']=at(flag)>0
            if k=='v201':assert not flag.any()
        if not is_test:
            y=b.d.y[order].astype(float)
            z=np.where(top,1./np.log2(rank+2.),0.)
            gain=at(z*y)/np.maximum(m.ideal,1.)
            np.testing.assert_allclose(gain[ok],ref[k],atol=2.e-15,rtol=0.)
            frame[k]=gain
            frame[k+'_contacts']=at(z*3.*(y==3))/np.maximum(m.ideal,1.)
            frame[k+'_top']=y[st]
            if k!='v209':
                d=frame.v209-gain
                assert (d>=-opp-1.e-14).all()
                assert np.all(np.abs(d[change==0])<1.e-14)
    return frame

def source():
    def get(path):return pd.read_csv(ROOT/path,float_precision='round_trip').set_index('query_index')
    t=get('results_v209/combined/per_query.csv.gz').rename(columns={'joint':'v209'})
    t['v183']=get('results_v183/families/per_query.csv.gz').loc[t.index,'expensive']
    t['component']=get('results_v21/audit/clusters.csv.gz').loc[t.index,'component']
    assert len(t)==31292
    phrases,items=history('train')
    day=read('train','day')
    library=(np.unique(phrases[day[group_starts(read('train','g'))]<=2]),np.unique(items[day<=2]))
    frames=[]
    for d in range(5):
        frames.append(measure(*train_scores(d),phrases,items,library,t))
        gc.collect()
        print('D',d,len(frames[-1]),'max RSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    train=pd.concat(frames,ignore_index=True)
    assert train.eligible.sum()==31292
    del frames,phrases,items,day
    phrases,items=history('test')
    test=measure(*test_scores(),phrases,items,library)
    assert len(test)==29368
    print('Train and test verified',len(train),len(test),'max RSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    return train,test
