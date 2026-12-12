"""Independent Python reference for the three V178 voting rules. No model fitting."""
from collections import Counter
from types import SimpleNamespace as NS
from pathlib import Path
import base64, gzip, hashlib, io, json, math, zlib
import numpy as np
import pandas as pd

from v178.edge import edge
from v70.consensus import heads

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v178/inspection/summary.json'
SEED=1780123
VERSIONS={161:'repeated',171:'specific',178:'veto'}
REQUIRED={'border':2,'veto':1,'protect':3}


def batches(sizes,item,name):
    sizes=np.asarray(sizes,dtype=np.int64)
    starts=np.cumsum(sizes)-sizes
    group=np.repeat(np.arange(len(sizes)),sizes)
    return NS(starts=starts,sizes=sizes,d=NS(item=np.asarray(item),group=group,
                                            rows=np.arange(len(group)),name=name))


def reference(items,old,new,history,contact,required):
    """One query, one threshold. Move a locked winner first, then filter two lists."""
    rows=range(len(items))
    previous=sorted(rows,key=lambda i:(-old[i],items[i]))
    proposed=sorted(rows,key=lambda i:(-new[i],items[i]))
    winner=previous[0]
    pin=history[winner]>0
    ranked=proposed.copy()
    if pin:
        ranked.remove(winner)
        ranked.insert(0,winner)
    incumbent=set(previous[:10])
    incoming=set(ranked[:10])-incumbent
    outgoing=incumbent-set(ranked[:10])
    assert len(incoming)==len(outgoing)
    votes=0
    for model in contact:
        change=math.fsum([float(model[i]) for i in incoming]+[-float(model[i]) for i in outgoing])
        if change>=-1.e-15:
            votes+=1
    accepted=votes>=required
    if accepted:
        final=ranked
    else:
        final=[i for i in ranked if i in incumbent]+[i for i in ranked if i not in incumbent]
    assert not pin or final[0]==winner
    assert set(final[:10])==(set(ranked[:10]) if accepted else incumbent)
    return previous,proposed,ranked,final,pin,votes


def compare(c,left,right):
    a,b=left[:10],right[:10]
    different=[i for i,(x,y) in enumerate(zip(a,b)) if x!=y]
    c['changed_top1']+=int(a[0]!=b[0])
    c['changed_top9_positions']+=sum(i<9 for i in different)
    c['changed_top10_order']+=int(a!=b)
    c['changed_top10_set']+=int(set(a)!=set(b))
    c['changed_positions']+=len(different)
    c['tenth_slot_changed']+=int(len(a)==10 and a[-1]!=b[-1])
    c['promoted_into_top10']+=len(set(b)-set(a))
    c['promoted_within_top10']+=sum(i in a and a.index(i)>j for j,i in enumerate(b))


def inspect(b,a,old,new,p,*,ids=None,exported=None,packed=None):
    actual=edge(b,a,old,new,p)
    assert set(actual)==set(REQUIRED)
    if ids is None:ids=b.d.item
    result={}
    for name,threshold in REQUIRED.items():
        c=Counter()
        versus={k:Counter() for k in (161,171)}
        expected=np.empty(len(old),dtype=np.int64)
        preserved=np.zeros(len(old),dtype=bool)
        offset=0
        for start,size in zip(b.starts.tolist(),b.sizes.tolist()):
            sl=slice(start,start+size)
            prev,proposal,ranked,out,pin,votes=reference(ids[sl],old[sl],new[sl],a[sl,8],p[:,sl,2],threshold)
            for position,row in enumerate(out):expected[start+row]=-position
            c['queries']+=1
            c['short_queries']+=int(size<10)
            c['exact_ten']+=int(size==10)
            c['base_score_ties']+=int(len(set(old[sl]))<size)
            c['proposed_score_ties']+=int(len(set(new[sl]))<size)
            c['pinned']+=int(pin)
            c['pin_restored_top1']+=int(pin and prev[0]!=proposal[0])
            c['pin_restored_top10_membership']+=int(pin and prev[0] not in proposal[:10])
            changes=set(prev[:10])!=set(ranked[:10])
            if changes:
                c['membership_proposals']+=1
                c[f'votes_{votes}']+=1
                c['accepted' if votes>=threshold else 'rejected']+=1
                c['rejected_kept_internal_change']+=int(votes<threshold and prev[:10]!=out[:10])
                c['multiple_replacements']+=int(len(set(ranked[:10])-set(prev[:10]))>1)
            else:
                assert votes==3
            c['order_changed_vs_proposed']+=int(out!=proposal)
            preserved[sl]=(out==proposal)
            compare(versus[161],prev,out)
            compare(versus[171],proposal,out)
            if exported is not None and name=='veto':
                order=sorted(range(size),key=lambda j:(-exported[start+j],ids[start+j]))
                assert order==out
                for ver,values in [(161,prev),(171,proposal),(178,out)]:
                    # Real file order is lexical, checked against the raw IDs below.
                    assert packed[ver][offset:offset+min(size,10)].tolist()==values[:10]
                offset+=min(size,10)
        np.testing.assert_array_equal(actual[name],expected)
        if exported is not None and name=='veto':
            np.testing.assert_array_equal(exported,np.where(preserved,new,expected))
            assert all(len(v)==offset for v in packed.values())
            c['verified_packed_positions_per_file']=offset
            c['changed_score_rows_vs_v171']=int(np.count_nonzero(new!=exported))
        assert c['accepted']+c['rejected']==c['membership_proposals']
        assert c['accepted']==versus[161]['changed_top10_set']
        result[name]=dict(counters=dict(c),vs_v161=dict(versus[161]),vs_v171=dict(versus[171]),
                          all_ranks_checked=len(expected),mismatches=0)
    return result


def synthetic():
    rng=np.random.default_rng(SEED)
    sizes=[14]*8+[1,2,8,9,10,11,12,25]+rng.integers(1,35,size=2048).tolist()
    # Numeric-looking strings distinguish lexical, numeric, and raw row order.
    labels=[str(i+1) for n in sizes for i in rng.permutation(n)]
    b=batches(sizes,labels,'synthetic')
    n=len(labels)
    a=np.zeros((n,9))
    a[:,8]=rng.choice([0.,1.,2.,np.nan],size=n,p=[.48,.25,.2,.07])
    old=rng.integers(-3,4,n).astype(float)
    new=rng.integers(-4,5,n).astype(float)
    p=rng.dirichlet([2.,1.,.5],size=(3,n))
    for i,(start,size) in enumerate(zip(b.starts,b.sizes)):
        sl=slice(start,start+size)
        if i<8:
            old[sl]=-np.arange(size)
            new[sl]=old[sl]
            new[start+10]=4.
            new[start+2]=2.
            a[start,8]=float(i>=4)
            # Exactly one in/out pair and exactly 0,1,2 or 3 nonnegative votes.
            p[:,sl]=[.5,.25,.25]
            p[:,start+10]=[.625,.25,.125]
            p[:i%4,start+10]=[.375,.25,.375]
            if i==5:p[0,start+10]=[.5,.25,.25]
            if i==6:p[0,start+10]=[.5+5.e-16,.25,.25-5.e-16]
        elif i%9==0:p[:,sl]=[.5,.25,.25]
        elif i%9==1:new[sl]=old[sl]
        elif i%9==2:new[sl]=0.
        elif i%9==3:p[:,sl]=[1.,0.,0.]
        elif i%9==4:p[:,sl]=[0.,0.,1.]
    result=inspect(b,a,old,new,p)
    for r in result.values():
        c=r['counters']
        assert all(c[f'votes_{i}']>0 for i in range(4))
        assert c['pin_restored_top10_membership']>0 and c['multiple_replacements']>0
        assert min(c['rejected_kept_internal_change'],c['base_score_ties'],c['proposed_score_ties'])>0
    return result


def test_edge():
    synthetic()


def artifact(v):
    return ROOT/f'results_v{v}/decision'/VERSIONS[v]


def file_sha(path,compressed=False):
    with (gzip.open(path,'rb') if compressed else path.open('rb')) as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read_test():
    keys=['search_id','item_id']
    columns=keys+['user_item_views_7d']
    data=pd.read_csv(ROOT/'data/test.csv.gz',usecols=columns,dtype={k:str for k in keys},keep_default_na=False)
    q=data.search_id.to_numpy()
    ids=data.item_id.to_numpy()
    assert np.all((q[1:]>q[:-1])|((q[1:]==q[:-1])&(ids[1:]>ids[:-1])))
    starts=np.r_[0,np.flatnonzero(q[1:]!=q[:-1])+1]
    sizes=np.diff(np.r_[starts,len(q)])
    assert sizes.max()<=256
    b=batches(sizes,np.arange(len(ids))-np.repeat(starts,sizes),'test')
    for name,actual in [('g',b.d.group),('item',b.d.item)]:
        np.testing.assert_array_equal(np.load(ROOT/f'cache/{name}_test.npy'),actual)
    a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    viewed=pd.to_numeric(data.user_item_views_7d,errors='coerce').to_numpy()
    np.testing.assert_array_equal(viewed>0,a[:,8]>0)
    digest=hashlib.sha256()
    for search,item in zip(q,ids):
        digest.update(f'{len(search)}:{search}{len(item)}:{item}'.encode('utf8'))
    scores={};packed={}
    for v in VERSIONS:
        folder=artifact(v)
        meta=json.loads((folder/'export.json').read_text())
        path=folder/'scores.npy'
        scores[v]=np.load(path)
        assert np.isfinite(scores[v]).all() and scores[v].shape==q.shape
        assert file_sha(path)==meta['score_vector_sha256']
        path=folder/'submission-top10.txt'
        header,fingerprint,encoded=path.read_text(encoding='ascii').splitlines()
        assert header=='BOOTCAMP-TOP10-1' and fingerprint==digest.hexdigest()
        assert file_sha(path)==meta['packed_sha256']
        stream=zlib.decompressobj()
        raw=stream.decompress(base64.b64decode(encoded,validate=True))+stream.flush()
        assert stream.eof and not stream.unused_data and not stream.unconsumed_tail
        packed[v]=np.frombuffer(raw,dtype=np.uint8)
        path=folder/'submission.csv'
        assert file_sha(path)==file_sha(folder/'submission.csv.gz',True)==meta['csv_sha256']
        seen=0
        for part in pd.read_csv(path,dtype={k:str for k in keys},float_precision='round_trip',chunksize=100000):
            assert list(part)==keys+['score']
            sl=slice(seen,seen+len(part))
            np.testing.assert_array_equal(part.search_id.to_numpy(),q[sl])
            np.testing.assert_array_equal(part.item_id.to_numpy(),ids[sl])
            np.testing.assert_array_equal(part.score.to_numpy(),scores[v][sl])
            seen+=len(part)
        assert seen==len(q)
        print('verified files',v,seen,flush=True)
    p=heads(b)
    check=io.BytesIO()
    np.save(check,p,allow_pickle=False)
    manifest=folder.parent/'vs_v171.json'
    assert hashlib.sha256(check.getbuffer()).hexdigest()==json.loads(manifest.read_text())['head_sha256']
    assert p.shape==(3,len(ids),3) and np.isfinite(p).all() and p.min()>=0
    np.testing.assert_allclose(p.sum(axis=2),1.,atol=2.e-6,rtol=0.)
    out=inspect(b,a,scores[161],scores[171],p,ids=ids,exported=scores[178],packed=packed)
    for v in [161,171]:
        expected=json.loads((artifact(178).parent/f'vs_v{v}.json').read_text())
        for k,val in out['veto'][f'vs_v{v}'].items():
            if k in expected:assert val==expected[k]
    return out


if __name__=='__main__':
    s=synthetic()
    print('synthetic passed',s['veto']['counters'],flush=True)
    real=read_test()
    result=dict(seed=SEED,synthetic=s,test=real,
        check='Independent Python sort, lexical tie-break, set differences, and per-query vote. Verified all three raw CSV, compressed CSV, NPY and packed TXT artifacts for V161, V171 and V178.',
        selected='veto')
    OUT.parent.mkdir(exist_ok=True,parents=True)
    OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(real['veto'])
