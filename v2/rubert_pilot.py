"""Predeclared hash-selected RuBERT-tiny2 sentence retrieval pilot on day 3."""
import hashlib
import json
import os
from pathlib import Path
import time
import sys
import urllib.request
import shutil
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','RAYON_NUM_THREADS']:
    os.environ[name]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
import pandas as pd
import onnxruntime as rt
from tokenizers import Tokenizer
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, blend_scores
CACHE=ROOT/'cache'
MODEL=HERE/'models'/'rubert'
FILES={
    'model.onnx':('https://huggingface.co/Vades/rubert-tiny2-onnx-optim/resolve/4c01a78b769b5bf9cc51b4d6ae7c95e5bf0bd352/bert-onnx-optim/model_optimized.onnx','86c43f027d1bd62b8323496d0052e2702c7d76e75259e8c5f6c8d2a725bb29f9'),
    'tokenizer.json':('https://huggingface.co/cointegrated/rubert-tiny2/resolve/e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae/tokenizer.json','45cc9f974145661db6bc020795839d1dc371adc19a9c78b910393209b4fe5efc')
}

def get(n):
    return np.load(CACHE/(n+'.npy'),mmap_mode='r')

def setup():
    MODEL.mkdir(parents=True,exist_ok=True)
    for name,(url,checksum) in FILES.items():
        path=MODEL/name
        if not path.exists():
            with urllib.request.urlopen(url) as src,path.open('wb') as dest:
                shutil.copyfileobj(src,dest)
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=checksum: raise ValueError(f'Checksum mismatch for {name}')
    opts=rt.SessionOptions()
    opts.intra_op_num_threads=1
    opts.inter_op_num_threads=1
    sess=rt.InferenceSession(str(MODEL/'model.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
    tokenizer=Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    tokenizer.enable_truncation(40)
    tokenizer.no_padding()
    return sess,tokenizer

def embed(texts,sess,tokenizer,progress=False):
    chunksize=96
    vec=np.empty((len(texts),312),dtype='float32')
    for start in range(0,len(texts),10000):
        tokens=[x.ids for x in tokenizer.encode_batch(texts[start:start+10000])]
        order=sorted(range(len(tokens)),key=lambda i:len(tokens[i]))
        for pos in range(0,len(order),chunksize):
            idx=order[pos:pos+chunksize]
            slen=len(tokens[idx[-1]])
            ids=np.zeros((len(idx),slen),dtype=np.int64)
            mask=np.zeros_like(ids)
            for i,k in enumerate(idx):
                t=tokens[k]
                ids[i,:len(t)]=t
                mask[i,:len(t)]=1
            X=sess.run(['last_hidden_state'],{'input_ids':ids,'attention_mask':mask,'token_type_ids':np.zeros_like(ids)})[0][:,0,:]
            vec[start+np.array(idx)]=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-10)
        if progress: print('sentences encoded',start+len(tokens),'at',time.monotonic(),flush=True)
    return vec

def sample():
    g,day,y=(get(k) for k in ['g_train','day_train','y_train'])
    sel=day==3
    eligible=np.unique(g[sel & (y>0)])
    def hash_id(i):
        return hashlib.blake2b(f'rubert-day3-pilot-v1-{i}'.encode(),digest_size=8).digest()
    picked=np.array(sorted(eligible,key=hash_id)[:1000])
    rows=sel & np.isin(g,picked)
    return picked,rows

def pilot():
    ids,rows=sample()
    frames=[]
    offset=0
    for df in pd.read_csv(ROOT/'data'/'train.csv.gz',usecols=['query','title'],dtype=str,keep_default_na=False,chunksize=100000):
        frames.append(df[rows[offset:offset+len(df)]])
        offset+=len(df)
    sample_df=pd.concat(frames,ignore_index=True)
    idx,unique=pd.factorize(pd.concat([sample_df['query'],sample_df['title']],ignore_index=True),sort=False)
    n=len(sample_df)
    print('sample',n,'rows,',len(unique),'unique texts',flush=True)
    sess,tokenizer=setup()
    start=time.monotonic()
    E=embed(unique.tolist(),sess,tokenizer,progress=True)
    seconds=time.monotonic()-start
    cosine=(E[idx[:n]]*E[idx[n:]]).sum(axis=1)
    g=get('g_train')[rows]
    item=get('item_train')[rows]
    y=get('y_train')[rows]
    metric=PreparedNDCG(g,item,y)
    valid_rows=rows[get('valid_mask')]
    baseline=blend_scores(g,get('pred_boost_valid')[valid_rows],get('pred_nn_valid')[valid_rows],.6)
    ndcg=metric.per_query(baseline)
    first=np.isin(metric.group_ids,ids[:500])
    weights={}
    for w in [.1,.2]:
        score=metric.per_query(blend_scores(g,baseline,cosine,w))
        diff=score-ndcg
        se=diff.std(ddof=1)/np.sqrt(len(diff))
        weights[str(w)]=dict(ndcg=float(score.mean()),delta=float(diff.mean()),
            halves=[float(diff[first].mean()),float(diff[~first].mean())],
            ci95=[float(diff.mean()-1.96*se),float(diff.mean()+1.96*se)])
    bench=dict(groups=int(len(ids)),rows=int(n),sentences=int(len(unique)),seconds=seconds,
               seconds_per_10000=seconds/len(unique)*10000,baseline=float(ndcg.mean()),
               cosine=metric.mean(cosine),weights=weights)
    bench['passed_predeclared']=any(v['delta']>=.0007 and min(v['halves'])>0 for v in weights.values())
    (HERE/'rubert_pilot.json').write_text(json.dumps(bench,indent=2))
    print(json.dumps(bench,indent=2),flush=True)

if __name__=='__main__':
    pilot()
