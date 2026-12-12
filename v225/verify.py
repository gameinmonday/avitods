"""Independently verify file encoding and every prediction against the research implementation."""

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
OUT=ROOT/'results_v225/decision'
DEST=OUT/'memory'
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
    if not recipe.is_file():recipe=ROOT/'v225/reference/decision/choice.json'
    assert sha(recipe)==receipt['choice_sha256']
    choice=json.loads(recipe.read_text())
    assert choice['sha256']==sha(ROOT/'v225/decision.py')
    for f,h in choice['source_sha256'].items():assert sha(ROOT/f)==h
    prior_path=ROOT/'results_v222/decision/six/scores.npy'
    assert choice['selected']=='memory'

    assert receipt['vs_v222']==json.loads((OUT/'vs_v222.json').read_text())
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
    membership=0
    expected=[]
    def finish(lo,hi):
        nonlocal groups,max_size,changed,positions,leaders,membership
        n=hi-lo
        assert n>0
        groups+=1;max_size=max(max_size,n)
        new=sorted(range(n),key=lambda j:(-scores[lo+j],j))
        expected.extend(new[:10])
        if prior is not None:
            old=sorted(range(n),key=lambda j:(-prior[lo+j],j))
            membership+=int(set(new[:10])!=set(old[:10]))
            leaders+=int(new[0]!=old[0])

            assert all(scores[j] in (prior[j],prior[j]+.15) for j in range(lo,hi))
            changed+=int(new[:10]!=old[:10])
            positions+=sum(i!=j for i,j in zip(old[:10],new[:10],strict=True))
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
        assert membership==receipt['vs_v222']['changed_top10_set']
        assert changed==receipt['vs_v222']['changed_top10_order']
        assert positions==receipt['vs_v222']['changed_positions']
        assert leaders==receipt['vs_v222']['changed_top1']
    result=dict(membership_changes=membership if prior is not None else None,leader_changes=leaders if prior is not None else None,rows=rows,queries=groups,verified_positions=len(actual),index_bytes=width,
                order_changes=changed if prior is not None else None,changed_positions=positions if prior is not None else None,
                test_fingerprint=digest.hexdigest(),sha256=hashes,test_and_template_order=True,verified_v222=prior is not None,
                regenerated_four_hashes=True,verified_gzip=True,exact_score_roundtrip=True,verified_decoded_top10=True)
    (AUDIT/'files.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)



def parity():
    from types import SimpleNamespace as NS
    from v223.measures import measure
    from v223.memory import adjustments
    import pandas as pd
    x=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    g=np.load(ROOT/'cache/g_test.npy')
    b=NS(d=NS(group=g))
    rows=np.zeros((len(g),2),dtype=[('kind','u1'),('value','f4'),('flags','u1')])
    k=0
    for df in pd.read_csv(DATA/'test.csv.gz',usecols=['category','title','query'],keep_default_na=False,chunksize=80000):
        for cat,title,query in zip(df.category,df.title,df['query']):
            rows[k,0]=measure(query,int(cat))
            rows[k,1]=measure(title,int(cat))
            k+=1
    assert k==len(g)
    delta=adjustments(b,x[:,1].astype(float),rows)['memory']
    before=np.load(ROOT/'results_v222/decision/six/scores.npy')
    np.testing.assert_array_equal(before+delta,np.load(DEST/'scores.npy'))
    print('matched research prices on all',len(g),'impressions',flush=True)
if __name__=='__main__':
    import sys
    AUDIT.mkdir(exist_ok=True,parents=True)
    files()
    if '--research' in sys.argv:parity()
