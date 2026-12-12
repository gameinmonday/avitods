"""Independent, streaming V183/V198/V201 replay using raw titles, view times and prices."""
from argparse import ArgumentParser
from collections import defaultdict, Counter
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace as NS
import base64,csv,hashlib,gzip,json,math,re,zlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v198/inspection'
VERSIONS={171:'specific',178:'veto',183:'expensive',201:'follow'}
TOKEN=re.compile('[a-zа-я0-9]+')
def folder(v):return ROOT/f'results_v{v}/decision'/VERSIONS[v]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def decode(p):
    head,fp,code=p.read_text(encoding='ascii').splitlines()
    assert head=='BOOTCAMP-TOP10-1'
    stream=zlib.decompressobj()
    raw=stream.decompress(base64.b64decode(code,validate=True))+stream.flush()
    assert stream.eof and not stream.unused_data and not stream.unconsumed_tail
    return fp,raw
def parse(x):return float(np.float32(x))
def data(q,columns):
    titles=[];p=[];view=[];seconds=[];ids=[]
    for row in q:
        value=lambda k:row[columns[k]]
        ids.append(value('item_id'))
        titles.append(tuple(TOKEN.findall(value('title').lower().replace('ё','е'))))
        p.append(parse(value('price')))
        view.append(int(value('user_item_views_7d')))
        h=parse(value('user_item_hours_since_view') or 'nan')
        seconds.append(round(h*3600) if view[-1]>0 and math.isfinite(h) and h>=0 else None)
    return titles,p,view,seconds,ids

def signals(titles,p,view,seconds):
    # Plain tuple comparisons, no hashes or model feature caches.
    exact=defaultdict(list);unordered=defaultdict(list)
    for i,w in enumerate(titles):
        anchors=sum(len(t)>=3 and t.isalpha() for t in w)
        if anchors>=2:
            if len(w)>=5:exact[w].append(i)
            if len(w)>=3:unordered[tuple(sorted(w))].append(i)
    earlier=[0.]*len(titles)
    for family in exact.values():
        if len(family)<3:continue
        low=min(p[i] for i in family);same=all(p[i]==low for i in family)
        for i in family:
            if not view[i]:
                earlier[i]=-.4 if same else (-.1 if p[i]>low else 0.)
    position=[0.]*len(titles)
    for family in unordered.values():
        if len({titles[i] for i in family})<2:continue
        low=min(p[i] for i in family)
        for i in family:
            if p[i]>max(0.,low) and not view[i] and not earlier[i]:position[i]=-.1
    bonus=[.18 if t is not None and any(t0 is not None and 0<t0-t<=600 for t0 in seconds) else 0. for t in seconds]
    assert all(not b or not (e or d) for b,e,d in zip(bonus,earlier,position))
    return earlier,bonus,position

def spread(scores,order):
    result=[None]*len(scores)
    previous=math.inf
    ties=0
    for i,s in zip(order,sorted(scores,reverse=True)):
        if s>=previous:
            s=math.nextafter(previous,-math.inf)
            ties+=1
        result[i]=s
        previous=s
    return result,ties
def by_score(values,ids,part=None):
    if part is None:part=range(len(values))
    return sorted(part,key=lambda i:(-values[i],ids[i]))
def adjust(values,discount,ids):
    orig=by_score(values,ids)
    final=by_score([v+d for v,d in zip(values,discount)],ids,orig[:10])+orig[10:]
    assert sorted(orig[:10])==sorted(final[:10]) and orig[10:]==final[10:]
    return final
def compare(c,ref,candidate):
    a=ref[:10];b=candidate[:10]
    c['changed_top1']+=int(a[0]!=b[0])
    c['changed_top10_order']+=int(a!=b)
    c['changed_top10_set']+=int(set(a)!=set(b))
    c['changed_top9_positions']+=sum(i!=j for i,j in zip(a[:9],b[:9]))
    c['changed_positions']+=sum(i!=j for i,j in zip(a,b))
def examples():
    # Several equivalent word orders, same-second views, and both sides of 600s.
    titles=[('камера','для','дома')]*2+[('для','дома','камера')]+[('a',)]*5
    p=[10,20,20,1,1,1,1,1];seen=[0,0,1,1,1,1,1,1]
    times=[None,None,600,0,0,1201,1201,1300]
    old,b,d=signals(titles,p,seen,times)
    assert old==[0.]*8 and d==[0.,-.1]+[0.]*6
    assert b==[0.,0.,0.,.18,.18,.18,.18,0.]
    ids=['b','a','c']
    assert adjust([2,2,1],[0.,0.,0.],ids)==[1,0,2]
    s,n=spread([2,2,2],[0,2,1]);assert n==2 and by_score(s,ids)==[0,2,1]
    assert adjust([-.001*i for i in range(11)],[-.1]+[0.]*10,list(range(11)))==list(range(1,10))+[0,10]
def files(version):
    home=folder(version)
    meta=json.loads((home/'export.json').read_text())
    assert sha(home/'scores.npy')==meta['score_vector_sha256']
    v=np.load(home/'scores.npy')
    assert np.isfinite(v).all() and v.shape==(979632,)
    return v,meta
def checked_table(version,scores,meta):
    home=folder(version)
    assert sha(home/'submission.csv.gz')==meta['csv_gz_sha256']
    assert sha(home/'submission.csv')==meta['csv_sha256']
    with gzip.open(home/'submission.csv.gz','rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==meta['csv_sha256']
    with (home/'submission.csv').open(encoding='utf-8',newline='') as f:
        reader=csv.reader(f)
        assert next(reader)==['search_id','item_id','score']
        for i,row in enumerate(reader):
            assert len(row)==3 and float(row[2])==scores[i]
            yield row[:2]
        assert i+1==len(scores)
def validated(reference=True):
    examples()
    targets=[183,201] if reference else [183]
    vectors={};packed={};tables={};fingerprints={}
    for v in [171,178,*targets]:
        score,meta=files(v)
        vectors[v]=score
        if v in targets:
            p=folder(v)/'submission-top10.txt'
            assert sha(p)==meta['packed_sha256']
            fingerprints[v],packed[v]=decode(p)
            tables[v]=checked_table(v,score,meta)
    offset=0;slots=0;digest=hashlib.sha256();previous=''
    size=len(vectors[183])
    prior=np.empty(size,float);expected=np.empty(size,float)
    assigned=np.empty(size,float);seconds=np.empty(size,float);title_cost=np.empty(size,float)
    summary=Counter();effects={name:Counter() for name in ['V198','V194','V201','V201_after_V194']}
    by_day=defaultdict(Counter)
    with gzip.open(ROOT/'data/test.csv.gz','rt',encoding='utf-8',newline='') as raw:
        reader=csv.reader(raw)
        cols={k:i for i,k in enumerate(next(reader))}
        assert 'target' not in cols
        for key,batch in groupby(reader,key=lambda r:r[cols['search_id']]):
            q=list(batch);n=len(q);top=min(n,10)
            assert previous<key and 0<n<256
            previous=key
            t,p,seen,h,ids=data(q,cols)
            assert ids==sorted(set(ids))
            for item in ids:
                digest.update(f'{len(key)}:{key}{len(item)}:{item}'.encode('utf-8'))
                for v in targets:assert next(tables[v])==[key,item]
            old,bonus,d=signals(t,p,seen,h)
            sl=slice(offset,offset+n)
            origin=vectors[178][sl].tolist()
            scaled,ties=spread(vectors[171][sl].tolist(),by_score(origin,ids))
            base=[v+z for v,z in zip(scaled,old)]
            assert (base if any(old) else origin)==vectors[183][sl].tolist()
            with_history=[v+z for v,z in zip(base,bonus)]
            v183=by_score(base,ids)
            assert v183==by_score(vectors[183][sl],ids)
            v194=by_score(with_history,ids)
            v198=adjust(base,d,ids)
            final=adjust(with_history,d,ids)
            continuous,extra=spread(with_history,final)
            assert by_score(continuous,ids)==final
            for v,order in [(183,v183),(201,final)]:
                if v not in targets:continue
                assert packed[v][slots:slots+top]==bytes(order[:top])
                assert by_score(vectors[v][sl],ids)==order
            expected[sl]=continuous
            prior[sl]=base
            assigned[sl]=-np.argsort(final)
            seconds[sl]=bonus
            title_cost[sl]=d
            summary.update(dict(queries=1,rows=n,short=int(n<10),positions=top,prior_ties=ties,
                                score_ties=extra,history_rows=sum(1 for x in bonus if x),
                                discounted_rows=sum(1 for x in d if x),queries_history=int(any(bonus)),
                                queries_discount=int(any(d)),queries_both=int(any(bonus) and any(d))))
            compare(effects['V198'],v183,v198);compare(effects['V194'],v183,v194)
            compare(effects['V201'],v183,final);compare(effects['V201_after_V194'],v194,final)
            compare(by_day[q[0][cols['day']]],v183,final)
            slots+=top;offset+=n
    assert summary['queries']==29368 and offset==size and slots==287393
    for v in targets:
        assert next(tables[v],None) is None and len(packed[v])==slots
        assert fingerprints[v]==digest.hexdigest()
    print('raw independent checks passed',targets,summary,flush=True)
    # Only now call the production implementation.
    from v201.sequence import signals as actual,candidates,continuous as production
    from v197.cache import codes
    def arr(name):return np.load(ROOT/f'cache/{name}_test.npy',mmap_mode='r')
    g=arr('g');starts=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
    b=NS(starts=starts,sizes=np.diff(np.r_[starts,len(g)]),d=NS(group=g,item=arr('item'),rows=np.arange(len(g)),name='test'))
    ds=actual(b,arr('X'),codes('test'))
    np.testing.assert_array_equal(ds[0],seconds)
    np.testing.assert_array_equal(ds[1],title_cost)
    np.testing.assert_array_equal(candidates(b,prior,ds)['follow'],assigned)
    np.testing.assert_array_equal(production(b,prior,ds),expected)
    for name in ['V198','V201_after_V194']:assert effects[name]['changed_top10_set']==0
    if reference:
        np.testing.assert_array_equal(vectors[201],expected)
        p=folder(201).parent/'vs_v183.json'
        if p.exists():
            meta=json.loads(p.read_text())
            assert meta['view_step']==dict(effects['V194'])
            assert meta['title_step']==dict(effects['V201_after_V194'])
            assert meta['following_rows']==summary['history_rows'] and meta['reordered_rows']==summary['discounted_rows']
            assert meta['changed_scores']==int((vectors[183]!=expected).sum())
            for key,x in effects['V201'].items():
                if key in meta:assert meta[key]==x
    OUT.mkdir(exist_ok=True,parents=True)
    report=dict(counts=summary,vs_v183=effects,by_test_day=by_day,verified_files=targets,
        packed_sha256={v:sha(folder(v)/'submission-top10.txt') for v in targets},
        order='Lexical item ID at ties. The V201_after_V194 comparison uses the V194 ranking as its reference. All other comparisons use V183.',
        checks='Rebuilt V183, V194, V198 reordered and V201 follow using independent per-query Python from raw CSV fields and V171/V178 scores. Compared all V201 signals, ranks and continuous score values to production code. For each version in verified_files also compared raw CSV IDs and scores to NPY and gzip output and all positions of the decoded official TXT.')
    p=OUT/('v201.json' if reference else 'preflight.json')
    p.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(effects,flush=True)
if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--preflight',action='store_true',help='Check the intended V201 order before generating V201 files.')
    validated(not cli.parse_args().preflight)
