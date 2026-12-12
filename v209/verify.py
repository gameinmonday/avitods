"""Independent checks for V209 joint. File checks adapted from v206/verify_top.py.

Run python -m v209.verify for the full historical and test audit, or supply
one or more task names: files, train_pairs, test_pairs, test_order, train_orders.
The historical tasks require the archived V204 arrays and the V201 base.
"""
import base64
import csv
import gzip
import hashlib
import json
import io
import math
from pathlib import Path
import zlib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v209/decision'
DEST=OUT/'joint'
DATA=ROOT/'data'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

AUDIT=OUT.parent/"audit"

def files():
    receipt=json.loads((DEST/'export.json').read_text())
    hashes={name:sha(DEST/name) for name in ['scores.npy','submission.csv','submission.csv.gz','submission-top10.txt']}
    for k,j in [('scores.npy','score_vector_sha256'),('submission.csv','csv_sha256'),('submission.csv.gz','csv_gz_sha256'),('submission-top10.txt','packed_sha256')]:
        assert receipt[j]==hashes[k]
    with gzip.open(DEST/'submission.csv.gz','rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==hashes['submission.csv']
    recipe=OUT/'choice.json'
    if not recipe.is_file():recipe=ROOT/'v209/reference/decision/choice.json'
    assert sha(recipe)==receipt['choice_sha256']
    choice=json.loads(recipe.read_text())
    assert choice['sha256']==sha(ROOT/'v209/decision.py')
    for f,h in choice['source_sha256'].items():assert sha(ROOT/f)==h
    prior_path=ROOT/'results_v201/decision/follow/scores.npy'
    assert choice['selected']=='joint'
    assert choice['weights_sha256']==sha(WEIGHTS)
    assert receipt['vs_v201']==json.loads((OUT/'vs_v201.json').read_text())
    prior=None
    if prior_path.is_file():
        assert sha(prior_path)==choice['prior']
        prior=np.load(prior_path)
    scores=np.load(DEST/'scores.npy')
    assert np.isfinite(scores).all()
    raw=(DEST/'submission-top10.txt').read_bytes()
    assert len(raw)==receipt['packed_bytes']
    header,fingerprint,b64,empty=raw.split(b'\n')
    assert header==b'BOOTCAMP-TOP10-1' and empty==b''
    packed=base64.b64decode(b64,validate=True)
    stream=zlib.decompressobj()
    decoded=stream.decompress(packed)+stream.flush()
    assert stream.eof and not stream.unused_data and not stream.unconsumed_tail
    digest=hashlib.sha256()
    csv_digest=hashlib.sha256()
    compressed=io.BytesIO()
    gz=gzip.GzipFile("submission.csv.gz","wb",compresslevel=4,mtime=0,fileobj=compressed)
    data=bytearray(b"search_id,item_id,score\n")
    rows=groups=max_size=changed=positions=leaders=0
    expected=[]
    def finish(lo,hi):
        nonlocal groups,max_size,changed,positions,leaders
        n=hi-lo
        assert n>0
        groups+=1;max_size=max(max_size,n)
        new=sorted(range(n),key=lambda j:(-scores[lo+j],j))
        expected.extend(new[:10])
        if prior is not None:
            old=sorted(range(n),key=lambda j:(-prior[lo+j],j))
            assert new[10:]==old[10:]
            leaders+=int(new[0]!=old[0])
            assert set(new[:10])==set(old[:10])
            assert all(prior[lo+i]==scores[lo+j] for i,j in zip(old,new,strict=True))
            changed+=int(new!=old)
            positions+=sum(i!=j for i,j in zip(old,new,strict=True))
    with gzip.open(DATA/'test.csv.gz','rt',encoding='utf-8-sig',newline='') as t, \
         (DATA/'sample_submission.csv').open(encoding='utf-8-sig',newline='') as s, \
         (DEST/'submission.csv').open(encoding='utf-8-sig',newline='') as p:
        raw_test,template,pred=map(csv.reader,(t,s,p))
        assert next(raw_test)[:2]==['search_id','item_id']
        assert next(template)==next(pred)==['search_id','item_id','score']
        start=0;last=None
        for a,b,c in zip(raw_test,template,pred,strict=True):
            assert len(c)==3 and a[:2]==b[:2]==c[:2]
            key=tuple(a[:2])
            assert all(key) and (last is None or last<key)
            if last is not None and key[0]!=last[0]:
                finish(start,rows)
                start=rows
            q,i=key
            digest.update(f'{len(q)}:{q}{len(i)}:{i}'.encode('utf-8'))
            x=float(c[2])
            assert math.isfinite(x) and x==scores[rows]
            data.extend(f'{q},{i},{scores[rows]:.17g}\n'.encode())
            if len(data)>=1024**2:
                csv_digest.update(data);gz.write(data);data.clear()
            last=key;rows+=1
        finish(start,rows)
    csv_digest.update(data);gz.write(data);gz.close()
    assert csv_digest.hexdigest()==hashes['submission.csv']
    assert hashlib.sha256(compressed.getbuffer()).hexdigest()==hashes['submission.csv.gz']
    assert rows==len(scores)==receipt['rows']
    assert groups==receipt['queries'] and len(expected)==receipt['top_indices']
    assert digest.hexdigest()==fingerprint.decode('ascii')==receipt['test_fingerprint']
    width=1 if max_size<=256 else (2 if max_size<=65536 else 4)
    assert len(decoded)==width*len(expected)
    actual=[int.from_bytes(decoded[i:i+width],'little') for i in range(0,len(decoded),width)]
    assert actual==expected
    reencoded=b''.join(i.to_bytes(width,'little') for i in expected)
    regenerated=b'BOOTCAMP-TOP10-1\n'+digest.hexdigest().encode()+b'\n'+base64.b64encode(zlib.compress(reencoded,9))+b'\n'
    assert regenerated==raw
    vector=io.BytesIO()
    np.save(vector,scores,allow_pickle=False)
    assert hashlib.sha256(vector.getbuffer()).hexdigest()==hashes['scores.npy']
    if prior is not None:
        assert changed==receipt['vs_v201']['changed_top10_order']
        assert positions==receipt['vs_v201']['changed_positions']
        assert leaders==receipt['vs_v201']['changed_top1']
    result=dict(leader_changes=leaders if prior is not None else None,rows=rows,queries=groups,verified_positions=len(actual),index_bytes=width,
                order_changes=changed if prior is not None else None,changed_positions=positions if prior is not None else None,
                test_fingerprint=digest.hexdigest(),sha256=hashes,test_and_template_order=True,verified_v201=prior is not None,
                regenerated_four_hashes=True,verified_gzip=True,exact_score_roundtrip=True,verified_decoded_top10=True)
    (AUDIT/'files.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)

# Fresh parser, matching and feature arithmetic. Only the audit references and
# the V201 base vectors come from the ranking code.
import re
from collections import Counter
import pandas as pd

WEIGHTS=OUT.parent/'learn/weights.json'
if not WEIGHTS.is_file():WEIGHTS=ROOT/'v209/reference/learn/weights.json'
F_NAMES='same_n adjacent_n frac_n same_len near_len six_len spaces upper multiupper latin digits hasdigits no_digits punct bothpunct same_marks many_marks layout prefix1 prefix2 prefix3 prefix4 suffix1 suffix2 suffix3 both_edges one_gap two_gaps identical raw match shape initial tokenlen numeric_kind adjacent shape_all initial_all digitmask_all tokenlen_all price oddprice odd_both end100 end1000 ratio near75 near90 intercept'.split()
COLS={0:'pctr',1:'price',2:'item_age_days',4:'location_id',8:'user_item_views_7d',9:'user_logcat_views_7d',12:'user_logcat_hours_since_view',13:'user_logcat_median_view_price_7d'}
PROXY=Path('/dev/shm/avito204')
WORD=re.compile('[a-zA-Zа-яА-ЯёЁ0-9]+')
NUMBER=re.compile('[0-9]')
SHAPE={ord(c):str(j+1) for j,s in enumerate(['0123456789','abcdefghijklmnopqrstuvwxyz','ABCDEFGHIJKLMNOPQRSTUVWXYZ',
     ''.join(chr(i) for i in range(ord('а'),ord('я')+1))+'ё',''.join(chr(i) for i in range(ord('А'),ord('Я')+1))+'Ё']) for c in s}
def arr(k,split):return np.load(ROOT/f'cache/{k}_{split}.npy',mmap_mode='r')
def save(name,d):
    (AUDIT/f'{name}.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print(name,d,flush=True)

def raw_batches(split):
    # Recreate groups from the original CSV. Read no target column.
    names=['search_id','item_id','day','title',*COLS.values()]
    g=arr('g',split);day=arr('day',split)
    offset=q0=0;held=None
    def output(frame,offset,q0):
        q=frame.search_id.to_numpy()
        s=np.r_[0,np.flatnonzero(q[1:]!=q[:-1])+1,len(q)]
        row=np.repeat(np.arange(len(s)-1),np.diff(s))
        sl=slice(offset,offset+len(q))
        assert np.array_equal(g[sl],row+q0)
        d=frame.day.to_numpy(dtype=np.int32)
        assert np.array_equal(d,day[sl]) and np.array_equal(d,d[s[row]])
        item=frame.item_id.to_numpy()
        assert np.all((q[1:]>q[:-1])|((q[1:]==q[:-1])&(item[1:]>item[:-1])))
        return sl,s,row,d
    for part in pd.read_csv(DATA/f'{split}.csv.gz',usecols=names,keep_default_na=False,
                            na_values={k:[''] for k in COLS.values()},chunksize=18000):
        if held is not None:part=pd.concat([held,part],ignore_index=True)
        cut=np.flatnonzero(part.search_id.to_numpy()!=part.search_id.iloc[-1])[-1]+1
        held=part.iloc[cut:].copy()
        frame=part.iloc[:cut]
        sl,s,row,d=output(frame,offset,q0)
        yield sl,s,row,d,frame
        offset=sl.stop;q0+=len(s)-1
    sl,s,row,d=output(held,offset,q0)
    yield sl,s,row,d,held
    assert sl.stop==len(g)

def shape_digest(fmt):
    # The published C++ model uses a 64-bit FNV-style rolling hash for the
    # shape codes. Starting with 1 permits occasional leading-digit aliases.
    v=1
    for ch in fmt:v=((v^(ord(ch)-48))*1099511628211)&((1<<64)-1)
    return v

def parse(titles,need):
    # Exact string comparisons here, independently of the C++ hashing.
    n=len(titles)
    w=np.zeros((n,32),np.int32)
    exact_shape=np.zeros_like(w);shape=np.zeros_like(w);first=np.zeros_like(w,dtype=np.int8)
    width=np.zeros_like(w,dtype=np.int16);num=np.zeros_like(w,dtype=np.int8)
    meta=np.zeros((n,10),np.int32)
    vocab={};types={};hashed={};marks={};layouts={};raw={}
    for i in np.flatnonzero(need):
        title=titles[i]
        words=WORD.findall(title)
        if not 4<=len(words)<32:continue
        if sum(len(t)>=3 and NUMBER.search(t) is None for t in words)<2:continue
        layout=WORD.sub('\x01',title)
        mark=layout.replace('\x01','').replace(' ','')
        up=lat=dig=0
        for j,t in enumerate(words):
            tok=t.lower().replace('ё','е')
            fmt=t.translate(SHAPE)
            up+=fmt.count('3')+fmt.count('5')
            lat+=fmt.count('2')+fmt.count('3')
            dig+=fmt.count('1')
            w[i,j]=vocab.setdefault(tok,len(vocab)+1)
            exact_shape[i,j]=types.setdefault(fmt,len(types)+1)
            key=shape_digest(fmt)
            shape[i,j]=hashed.setdefault(key,len(hashed)+1)
            first[i,j]=int(fmt[0]);width[i,j]=len(t);num[i,j]='1' in fmt
        meta[i]=(len(words),len(title),title.count(' '),up,lat,dig,len(mark),marks.setdefault(mark,len(marks)+1),
                 layouts.setdefault(layout,len(layouts)+1),raw.setdefault(title,len(raw)+1))
    return meta,w,shape,first,width,num,exact_shape

def variables(x,i,j,price,literal=False):
    meta,w,shape,first,width,num,exact_shape=x
    if literal:shape=exact_shape
    l=meta[i];r=meta[j]
    n,m=l[:,0],r[:,0]
    mn=np.minimum(n,m);mx=np.maximum(n,m)
    assert np.all(mn>=4)
    t=np.arange(32)
    use=t<mn[:,None]
    matches=(w[i]==w[j])&use
    pre=np.argmin(matches,axis=1)
    back=(w[i[:,None],n[:,None]-1-t]==w[j[:,None],m[:,None]-1-t])&use
    suf=np.minimum(mn-pre,np.argmin(back,axis=1))
    def total(mat):return mat.sum(axis=1,dtype=np.int32)
    def common(a):return total((a[i]==a[j])&use)
    agree=total(matches)
    forms=common(shape);heads=common(first);lengths=common(width);numbers=common(num)
    adjacent=total(matches[:,1:]&matches[:,:-1])
    def same(k):return l[:,k]==r[:,k]
    def both(k):return (l[:,k]>0)&(r[:,k]>0)
    cl=np.abs(l[:,1]-r[:,1])
    punct=both(6)&same(7)
    a=price[i];b=price[j]
    near=np.minimum(a,b)/np.maximum(a,b)
    ia=a.astype(np.int64);ib=b.astype(np.int64);odd=ia%100!=0
    reciprocal=np.float32(1)/mx.astype(np.float32)
    def ratio(c):return c.astype(np.float32)*reciprocal
    columns=[n==m,mx-mn<=1,ratio(mn),cl==0,cl<=2,cl<=6,same(2),same(3),same(3)&(l[:,3]>1),same(4)&both(4),
             same(5)&both(5),both(5),(l[:,5]+r[:,5])==0,same(6),both(6),punct,punct&(l[:,6]>1),both(6)&same(8),
             pre>0,pre>=2,pre>=3,pre>=4,suf>0,suf>=2,suf>=3,(pre>0)&(suf>0),mx-pre-suf==1,mx-pre-suf==2,
             agree==mx,same(9),ratio(agree),ratio(forms),ratio(heads),ratio(lengths),ratio(numbers),ratio(adjacent),
             forms==mx,heads==mx,(numbers==mx)&(l[:,5]>0),lengths==mx,
             a==b,(a==b)&odd,odd&(ib%100!=0),odd&(ia%100==ib%100),odd&(ia%1000==ib%1000),near,near>=.75,near>=.90]
    assert len(columns)==48
    return np.column_stack(columns).astype(np.float32)

def examples(x,st,row,i,j,eligible,age,loc,price):
    p=[];q=[]
    for a,b in zip(i,j):
        lo,hi=st[row[a]:row[a]+2]
        for u in (a,b):
            d=np.abs(age[lo:hi]-age[u])
            ok=eligible[lo:hi]&(loc[lo:hi]==loc[u])&(d>=1)
            if ok.any():
                v=lo+np.argmin(np.where(ok,d,np.inf))
                p.extend([a,u]);q.extend([b,v])
    p=np.asarray(p,dtype=np.int32);q=np.asarray(q,dtype=np.int32)
    f=variables(x,p,q,price)
    altered=(f!=variables(x,p,q,price,True)).any(axis=1)
    return f.reshape(-1,2,48),p[::2],int(altered.sum())

def evidence(features,beta,i,j,band,ctr,price,age):
    # All 19 maxima are recomputed for the two active time bands.
    vals=beta[:,-1].copy()
    for c in range(48):vals+=features[:,c]*beta[:,c]
    value=np.clip(np.trunc(20*(vals+3)+.5),0,255).astype(np.uint8)
    out=np.zeros((len(price)*2,19),np.uint8)
    for u,v in ((i,j),(j,i)):
        key=2*u+band
        better=ctr[v]>ctr[u];newer=age[v]<age[u]
        cheap=price[v]<price[u];dear=price[v]>price[u];equal=price[v]==price[u]
        flags=[cheap,dear,equal,better,~better,newer,~newer,cheap&better,cheap&~better,dear&better,dear&~better,
               equal&better,equal&~better,cheap&newer,dear&~newer,features[:,28]==1,features[:,28]==0]
        for k,take in enumerate(flags,start=2):
            np.maximum.at(out[:,k],key[take],value[take])
    keys=np.r_[2*i+band,2*j+band]
    z=np.r_[value,value]
    order=np.lexsort((-z.astype(np.int32),keys))
    keys=keys[order];z=z[order]
    if len(keys):
        first=np.r_[0,np.flatnonzero(np.diff(keys))+1]
        out[keys[first],0]=z[first]
        second=first[np.diff(np.r_[first,len(keys)])>1]+1
        out[keys[second],1]=z[second]
    return out.reshape(-1,2,19)

def correction(data,seen):
    # Apply the two inclusive quantized logit thresholds independently.
    def match(c,k):return (data[:,:2,c]>=k).any(axis=1)
    copy=match(17,60)
    change=.2*copy+.1*(copy&match(2,60))+.15*match(15,90)+.15*match(7,90)+.15*match(1,90)
    return np.where(seen==0,-np.minimum(change,.4),0.)

def slate_pairs(row,st):
    after=st[row+1]-np.arange(len(row))-1
    i=np.repeat(np.arange(len(row)),after)
    j=1+i+np.arange(after.sum())-np.repeat(after.cumsum()-after,after)
    assert np.all(i<j) and np.all(row[i]==row[j])
    return i,j
def audit_pairs(split,test_reference=None):
    assert split in ('train','test')
    test=split=='test'
    config=json.loads(WEIGHTS.read_text())
    assert config['fields']==F_NAMES
    for p,h in config['inputs'].items():assert sha(ROOT/p)==h
    beta=np.array(config['weights'],float)[None,:]
    if not test:
        weights=pd.read_csv(ROOT/'results_v204/coefs.csv',float_precision='round_trip')
        assert list(weights)==F_NAMES
        trained=weights.to_numpy()
        ref=np.load(PROXY/'proxy.npy',mmap_mode='r')
        gap=np.load(PROXY/'gap.npy',mmap_mode='r')
    else:
        ref=test_reference
    examples_x=[];days=[];fold=[]
    nrows=ngroups=gap_row=0
    count=Counter();dates=Counter()
    for batch,(sl,st,row,d,frame) in enumerate(raw_batches(split)):
        n=len(frame)
        g=arr('g',split)[sl].copy()
        original=arr('X',split)[sl]
        values={k:frame[name].to_numpy(dtype=np.float32) for k,name in COLS.items()}
        for k,v in values.items():np.testing.assert_array_equal(v,original[:,k])
        ctr,price,age,loc=(values[k] for k in (0,1,2,4))
        i,j=slate_pairs(row,st)
        count['all_pairs']+=len(i)
        priced=(price>0)&(price<1.e12)
        ok=priced[i]&priced[j]&(loc[i]==loc[j])
        i=i[ok];j=j[ok]
        sec=np.abs(age[i]-age[j])*np.float32(86400.)
        ages64=frame.item_age_days.to_numpy(dtype=np.float64)
        rawsec=np.abs(ages64[i]-ages64[j])*86400
        # The model's input is the shared float32 cache. Boundaries in raw
        # decimal days can differ for very old items, so quantify that too.
        for limit in [0,40,90,3600,86400]:
            count['source_precision_crossings_'+str(limit)]+=int(np.sum((sec<=limit)!=(rawsec<=limit)))
        small=(sec>0)&(sec<=40)
        day=(sec>90)&(sec<=86400)
        need=np.zeros(n,bool)
        need[i[day]]=True;need[j[day]]=True
        if not test:need|=np.isin(row,np.unique(row[i[small]]))
        x=parse(frame.title.to_numpy(),need&priced)
        eligible=x[0][:,0]>0
        ok=eligible[i]&eligible[j]
        if not test:
            ix=small&ok
            X,idx,aliases=examples(x,st,row,i[ix],j[ix],eligible,age,loc,price)
            examples_x.append(X);days.append(d[idx].copy());fold.append(g[idx]%2)
            count['training_shape_aliases']+=aliases
            count['within_40s']+=int(ix.sum())
        ix=day&ok
        i=i[ix];j=j[ix];sec=sec[ix]
        band=(sec>3600).astype(np.int32)
        count['active_pairs']+=len(i)
        count['within_hour']+=int((band==0).sum())
        if test:coef=np.broadcast_to(beta,(len(i),49))
        else:
            models=np.where(d[i]==0,g[i]%2,np.minimum(d[i]+1,4))
            coef=trained[models]
        f=variables(x,i,j,price)
        r=evidence(f,coef,i,j,band,ctr,price,age)
        exact=variables(x,i,j,price,True)
        count['scoring_shape_aliases']+=int((f!=exact).any(axis=1).sum())
        alternative=evidence(exact,coef,i,j,band,ctr,price,age)
        count['different_discounts_if_literal_unchanged_model']+=int(np.sum(correction(r,values[8])!=correction(alternative,values[8])))
        np.testing.assert_array_equal(r,ref[sl,:2,:])
        if not test:
            use=d==4;nx=int(use.sum())
            jj=d[i]==4
            cold=evidence(f[jj],np.broadcast_to(trained[2],(jj.sum(),49)),i[jj],j[jj],band[jj],ctr,price,age)
            np.testing.assert_array_equal(cold[use],gap[gap_row:gap_row+nx,:2,:])
            gap_row+=nx
        count['discount_rows']+=int(np.sum(correction(r,values[8])!=0))
        nrows+=n;ngroups+=len(st)-1
        for key,val in zip(*np.unique(d,return_counts=True)):dates[str(key)]+=int(val)
        if batch%25==0:print(split,batch,nrows,dict(count),flush=True)
    assert nrows==len(ref)
    if not test:assert gap_row==len(gap)
    assert set(map(int,dates))==set(range(8,13) if test else range(5))
    result=dict(rows=nrows,queries=ngroups,day_rows=dict(dates),statistics=dict(count),gap_rows=gap_row,
        exact_proxy_entries=nrows*2*19,exact_gap_entries=gap_row*2*19,active_bands=['(90,3600]','(3600,86400]'],features=48,
        quantized_copy_threshold=60,quantized_peer_threshold=90,calendar_time='float32 difference in days times 86400 seconds')
    if not test:
        from sklearn.linear_model import LogisticRegression
        x=np.concatenate(examples_x);d=np.concatenate(days);fold=np.concatenate(fold)
        assert np.bincount(d).tolist()==config['counts']
        assert np.isfinite(x).all()
        checks=[]
        for mask,reference in zip([(d==0)&(fold==1),(d==0)&(fold==0),d==0,d<=1,d<=2,d<=4],[*trained,beta[0]],strict=True):
            model=LogisticRegression(C=.05,max_iter=400,tol=1.e-6).fit(x[mask].reshape(-1,48),np.tile([1,0],mask.sum()))
            coeff=np.r_[model.coef_[0],model.intercept_[0]]
            diff=float(np.abs(coeff-reference).max())
            print('proxy refit',int(mask.sum()),diff,flush=True)
            np.testing.assert_allclose(coeff,reference,atol=1.e-9,rtol=0.)
            checks.append(dict(observations=int(mask.sum()),max_coefficient_error=diff,iterations=int(model.n_iter_[0])))
        result['refits']=checks
        result['oriented_pairs_by_day']=np.bincount(d).tolist()
    else:
        receipt=json.loads((DEST/'export.json').read_text())
        assert count['discount_rows']==receipt['vs_v201']['proxy_nonzero']
    save(split+'_pairs',result)
def test_proxy():
    # Use the frozen C++ function only for the comparison side, and direct
    # compiler temporaries to the audit folder. No submission is regenerated.
    import ctypes,subprocess,tempfile
    from v204.fit import blocks,ptr
    with tempfile.TemporaryDirectory(dir=AUDIT) as temp:
        path=Path(temp)/'compare.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(ROOT/'v204/pairs.cpp'),'-o',str(path)],check=True)
        reference=ctypes.CDLL(str(path)).run
        p=ctypes.c_void_p
        reference.argtypes=[ctypes.c_int64,p,p,ctypes.c_int,p,p,p,p,ctypes.c_int,p,p]
        reference.restype=ctypes.c_int
        config=json.loads(WEIGHTS.read_text())
        coefficients=np.asarray(config['weights'],dtype=np.float64)
        values=np.zeros((len(arr('g','test')),4,19),np.uint8)
        for sl,day,g,args in blocks('test'):
            k=np.zeros(len(g),np.int32)
            assert reference(*args,ptr(k),ptr(coefficients),ptr(values[sl]),0,None,None)==0
    return values
def budget(g,a):
    # Independent grouping by a structured key and explicit sums by group.
    p,v,n,elapsed,m=(a[:,k].astype(float) for k in (1,8,9,12,13))
    j=np.flatnonzero((p>0)&(n>=2)&(elapsed>=0)&(m>0)&np.isfinite(p+n+m+elapsed))
    key=np.rec.fromarrays([g[j],n[j],elapsed[j],m[j]])
    _,ids=np.unique(key,return_inverse=True)
    ids=ids.ravel()
    def total(values):
        t=np.zeros(ids.max()+1)
        np.add.at(t,ids,values)
        return t[ids]
    p,v,n,elapsed,m=p[j],v[j],n[j],elapsed[j],m[j]
    ctr=np.clip(np.where(np.isfinite(a[j,0]),a[j,0],.01),.001,1.)
    unseen=v==0
    below=total((p<m)*v)
    above=total((p>m)*v)
    count=total(unseen)
    ok=(n-total(v)>=1)&(2*below<=n)&(2*above<=n)&(count>=4)&unseen
    sign=np.sign(m-p)*unseen
    B=(total(sign)-sign)/np.maximum(count-1,1)
    w=ctr*unseen
    W=(total(sign*w)-sign*w)/np.maximum(total(w)-w,.001)
    x=np.tanh(4*np.log(p/m))
    shift=.10*x*B+np.clip(.60*x*(B-W),-.20,.20)
    delta=np.zeros(len(a))
    delta[j[ok]]=np.clip(shift[ok],-.25,.25)
    return delta

def permutations(g,s,category,median):
    # Physical order is lexical for every search; sort separate same-size
    # batches. Reassign actual V201 score magnitudes after each permutation.
    starts=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
    sizes=np.diff(np.r_[starts,len(g)])
    indices=np.arange(len(s))
    before=np.empty_like(indices);middle=np.empty_like(indices);after=np.empty_like(indices)
    a=np.empty_like(s);b=np.empty_like(s)
    for k in np.unique(sizes):
        ix=starts[sizes==k,None]+np.arange(k)
        orig=np.take_along_axis(ix,np.argsort(-s[ix],axis=1,kind='stable'),axis=1)
        values=s[orig]
        assert np.all(np.diff(values,axis=1)<0)
        first=orig.copy()
        slots=orig[:,:10]
        swap=np.lexsort((slots,-(s[slots]+category[slots])),axis=1)
        first[:,:10]=np.take_along_axis(slots,swap,axis=1)
        a[first]=values
        last=first.copy()
        slots=first[:,3:10]
        swap=np.lexsort((slots,-(a[slots]+median[slots])),axis=1)
        last[:,3:10]=np.take_along_axis(slots,swap,axis=1)
        b[last]=values
        assert np.array_equal(last[:,:3],first[:,:3])
        assert np.array_equal(orig[:,10:],last[:,10:])
        assert np.array_equal(np.sort(orig[:,:10]),np.sort(last[:,:10]))
        before[ix]=orig;middle[ix]=first;after[ix]=last
    return (starts,before,middle,after,a,b)

def measures(y,order,starts):
    sizes=np.diff(np.r_[starts,len(order)])
    rank=np.arange(len(order))-np.repeat(starts,sizes)
    discount=np.where(rank<10,1./np.log2(2+rank),0.)
    # IDCG from closed-form cumulative weights: contacts precede opens.
    cumulative=np.r_[0,np.cumsum(1./np.log2(2+np.arange(10)))]
    c=np.minimum(10,np.add.reduceat(y==3,starts,dtype=int))
    t=np.minimum(10,np.add.reduceat(y>0,starts,dtype=int))
    ideal=cumulative[t]+2*cumulative[c]
    eligible=t>0
    val=np.add.reduceat(y[order]*discount,starts)
    contact=np.add.reduceat(3*(y[order]==3)*discount,starts)
    return eligible,val[eligible]/ideal[eligible],contact[eligible]/ideal[eligible]

def movement(base,new,starts):
    diff=base!=new
    return dict(changed_top1=int(diff[starts].sum()),changed_top10_order=int(np.logical_or.reduceat(diff,starts).sum()),
                changed_positions=int(diff.sum()),changed_top10_set=0)

def test_order(proxy):
    from v209.combine import apply
    from v204.rules import plans,masks
    from v206.decision import correction as released_budget
    from types import SimpleNamespace
    prior=np.load(ROOT/'results_v201/decision/follow/scores.npy')
    expected=np.load(DEST/'scores.npy')
    info=json.loads((DEST/'export.json').read_text())['vs_v201']
    a=arr('X','test');g=arr('g','test')
    assert np.array_equal(np.arange(len(g))-np.repeat(np.flatnonzero(np.r_[True,np.diff(g)!=0]),np.unique(g,return_counts=True)[1]),arr('item','test'))
    d=correction(proxy,a[:,8]);p=budget(g,a)
    starts,before,mid,last,step,final=permutations(g,prior,d,p)
    np.testing.assert_array_equal(expected,final)
    b=SimpleNamespace(starts=starts,sizes=np.diff(np.r_[starts,len(g)]),d=SimpleNamespace(group=g,item=arr('item','test')))
    np.testing.assert_array_equal(d,plans(masks(proxy),a[:,8]==0)['directed'])
    np.testing.assert_allclose(p,released_budget(b,a),atol=1.e-14,rtol=0.)
    candidate=apply(b,prior,d,p)['joint']
    np.testing.assert_array_equal(np.lexsort((b.d.item,-candidate,g)),last)
    changes=[movement(u,v,starts) for u,v in [(before,mid),(mid,last),(before,last)]]
    for ref,actual in zip([info['first'],info['second'],info],changes):
        assert all(ref[k]==v for k,v in actual.items())
    dates=arr('day','test')
    for day,meta in info['by_day'].items():
        mask=(prior!=final)&(dates==int(day))
        assert int(mask.sum())==meta['rows'] and np.logical_or.reduceat(mask,starts).sum()==meta['queries']
    save('test_order',dict(rows=len(g),queries=len(starts),catalog=changes[0],budget=changes[1],joint=changes[2],
         exact_test_vector=True,research_permutation_on_test_matches=True,unchanged_after10=True,
         budget_keeps_top3=True,preserved_score_distribution=True,day_counts_verified=True))

def train_orders():
    from v186.context import dataset
    from v203.check import anchor,reference
    from v200.evaluate import source
    from v209.combine import execute
    from v196.scarcity import changes
    from v204.rules import offsets
    table=pd.read_csv(OUT.parent/'combined/per_query.csv.gz',float_precision='round_trip').set_index('query_index')
    checks=pd.read_csv(OUT.parent/'combined/actions.csv',float_precision='round_trip')
    gap=pd.read_csv(OUT.parent/'combined/gap.csv',float_precision='round_trip').set_index('model')
    proxy=np.load(PROXY/'proxy.npy',mmap_mode='r')
    results=[]
    for day in [0,1,2,3,4,'gap']:
        cold=day=='gap'
        if cold:
            b,a,base,*_=source('gap')
            s=reference(b,a,base)
            x=np.load(PROXY/'gap.npy',mmap_mode='r')
        else:
            b,a,z=dataset(day)
            s=anchor(b,a,z)
            x=proxy[b.d.rows]
        g=b.d.group
        assert np.array_equal(np.arange(len(g))-np.repeat(b.starts,b.sizes),b.d.item)
        d=correction(x,a[:,8]);p=budget(g,a)
        np.testing.assert_array_equal(d,offsets(b,a,gap=cold)['directed'])
        np.testing.assert_allclose(p,changes(b,a)['combined'],atol=1.e-14,rtol=0.)
        starts,old,mid,last,_,final=permutations(g,s,d,p)
        np.testing.assert_array_equal(starts,b.starts)
        scored=execute(b,a,s,gap=cold)
        measured={}
        for name,order in [('v201',old),('catalog',mid),('joint',last)]:
            np.testing.assert_array_equal(np.lexsort((b.d.item,-scored[name],g)),order)
            ok,total,direct=measures(b.d.y,order,starts)
            if cold:
                assert abs(gap.loc[name,'ndcg']-total.mean())<1.e-14
            else:
                ids=g[starts][ok]
                expected=table.loc[ids,name].to_numpy()
                np.testing.assert_allclose(total,expected,rtol=0.,atol=2.e-15)
                ref=checks[(checks.day==day)&(checks.name==name)]
                assert abs(direct.sum()-ref.weighted_contacts.item())<1.e-11
                assert abs((total-direct).sum()-ref.weighted_opens.item())<1.e-11
            measured[name]=dict(ndcg=float(total.mean()),direct_contacts=float(direct.mean()))
        if cold:
            assert abs((measured['joint']['direct_contacts']-measured['v201']['direct_contacts'])-gap.loc['joint','contact_delta'])<1.e-14
        results.append(dict(day=day,rows=len(s),queries=len(starts),evaluated=int(ok.sum()),comparison=measured,
                            catalog=movement(old,mid,starts),budget=movement(mid,last,starts),joint=movement(old,last,starts)))
        print('checked day',day,len(s),int(ok.sum()),measured['joint'],flush=True)
        del x,b,a,s,scored
    assert sum(row['evaluated'] for row in results[:-1])==len(table)
    save('train_orders',dict(rows=len(table),exact_research_order=True,verified_direct_contacts=True,days=results))

def run():
    import sys
    AUDIT.mkdir(exist_ok=True,parents=True)
    tasks=sys.argv[1:] or ['files','train_pairs','test_pairs','test_order','train_orders']
    assert set(tasks)<={'files','train_pairs','test_pairs','test_order','train_orders'}
    if 'files' in tasks:files()
    if 'train_pairs' in tasks:audit_pairs('train')
    if 'test_pairs' in tasks or 'test_order' in tasks:
        v=test_proxy()
        if 'test_pairs' in tasks:audit_pairs('test',v)
        if 'test_order' in tasks:test_order(v)
        del v
    if 'train_orders' in tasks:train_orders()
if __name__=='__main__':run()
