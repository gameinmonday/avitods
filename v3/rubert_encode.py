"""Frozen int8 joint RuBERT encoder for a deterministic retrieval shortlist."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[key]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import argparse
import hashlib
import shutil
from urllib.request import urlopen
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import onnxruntime as rt
from tokenizers import Tokenizer

V3=Path(__file__).resolve().parent
ROOT=V3.parent
DEST=V3/'rubert'
DEST.mkdir(exist_ok=True)
WIDTH=312*3+9
K=12

def load(stem,folder=None):
    return np.load((folder or ROOT/'cache')/(stem+'.npy'),mmap_mode='r')

def shortlist(part):
    folder=ROOT/'cache'
    X=load('X_'+part); R=load('relative_'+part); S=load('pretrained_'+part)
    names=json.loads((folder/'names.json').read_text())
    rnames=json.loads((folder/'relative_names.json').read_text())
    snames=json.loads((folder/'pretrained_names.json').read_text())
    base=.65*X[:,names.index('pctr_pct')]+.20*R[:,rnames.index('txt_idf_prefix_query_coverage_pct')]+.15*S[:,snames.index('navec_pool_pct')]
    g=load('g_'+part); tie=load('item_'+part)
    ix=np.lexsort((tie,-base,g))
    starts=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1,len(g)]
    within=np.arange(len(g))-np.repeat(starts[:-1],np.diff(starts))
    mask=np.zeros(len(g),dtype=bool)
    mask[ix[within<K]]=True
    return mask

def pilot_rows():
    g,day,y=(load(k) for k in ('g_train','day_train','y_train'))
    train_pos=np.unique(g[(day<3)&(y>0)])
    groups=np.sort(np.random.default_rng(20271221).choice(train_pos,7000,replace=False))
    held=np.unique(g[(day==3)&(y>0)])
    keep=shortlist('train') & (np.isin(g,groups)|np.isin(g,held))
    rows=np.flatnonzero(keep)
    print('pilot groups + rows:',len(groups),len(held),len(rows),'training shortlisted targets:',np.unique(y[rows][day[rows]<3],return_counts=True),flush=True)
    return rows

def session():
    original=ROOT/'v2/models/rubert'
    required={
        'model.onnx':('https://huggingface.co/Vades/rubert-tiny2-onnx-optim/resolve/4c01a78b769b5bf9cc51b4d6ae7c95e5bf0bd352/bert-onnx-optim/model_optimized.onnx','86c43f027d1bd62b8323496d0052e2702c7d76e75259e8c5f6c8d2a725bb29f9'),
        'tokenizer.json':('https://huggingface.co/cointegrated/rubert-tiny2/resolve/e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae/tokenizer.json','45cc9f974145661db6bc020795839d1dc371adc19a9c78b910393209b4fe5efc')
    }
    if any(not (original/n).is_file() for n in required):
        original=DEST/'original'
        original.mkdir(exist_ok=True)
    for name,(url,expected) in required.items():
        artifact=original/name
        if not artifact.is_file():
            with urlopen(url) as src,artifact.open('wb') as dest:
                shutil.copyfileobj(src,dest)
        with artifact.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
                raise ValueError(f'Checksum mismatch for {name}')
    small=DEST/'rubert_int8.onnx'
    if not small.exists():
        from onnxruntime.quantization import quantize_dynamic,QuantType
        from onnx import TensorProto
        quantize_dynamic(str(original/'model.onnx'),str(small),per_channel=False,
                         op_types_to_quantize=['MatMul','Attention'],weight_type=QuantType.QInt8,
                         extra_options={'DefaultTensorType':TensorProto.FLOAT})
    options=rt.SessionOptions()
    options.intra_op_num_threads=options.inter_op_num_threads=1
    model=rt.InferenceSession(str(small),sess_options=options,providers=['CPUExecutionProvider'])
    tok=Tokenizer.from_file(str(original/'tokenizer.json'))
    tok.no_padding()
    tok.enable_truncation(40)
    return model,tok

def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-8)

def hidden_features(H,qm,tm):
    # q and t are contextual representations from one joint Transformer pass.
    Z=unit(H)
    q=unit(np.einsum('nld,nl->nd',Z,qm,dtype=np.float32))
    t=unit(np.einsum('nld,nl->nd',Z,tm,dtype=np.float32))
    affinity=Z@Z.transpose(0,2,1)
    affinity=np.where(qm[:,:,None]&tm[:,None,:],affinity,0)
    qmax=affinity.max(2); tmax=affinity.max(1)
    qlen=qm.sum(1); tlen=tm.sum(1)
    scalars=np.stack([(q*t).sum(1),qmax.sum(1)/np.maximum(qlen,1),
                      tmax.sum(1)/np.maximum(tlen,1),qmax.max(1),
                      np.where(qm,qmax,1).min(1),np.where(tm,tmax,1).min(1),
                      (q*unit(H[:,0])).sum(1),(t*unit(H[:,0])).sum(1),
                      tmax[np.arange(len(tmax)),tm.argmax(1)]],axis=1)
    return np.concatenate([unit(H[:,0]),np.abs(q-t),q*t,scalars],axis=1).astype('float16')

def batched_pairs(q,t,model,tok):
    rows=len(q)
    out=np.empty((rows,WIDTH),dtype=np.float16)
    encoded=tok.encode_batch(list(zip(q,t)))
    order=sorted(range(rows),key=lambda i:len(encoded[i].ids))
    for start in range(0,rows,96):
        pick=order[start:start+96]
        L=len(encoded[pick[-1]].ids); N=len(pick)
        ids=np.zeros((N,L),dtype=np.int64)
        typ=np.zeros_like(ids); att=np.zeros_like(ids); usable=np.zeros((N,L),bool)
        for j,i in enumerate(pick):
            token=encoded[i]; length=len(token.ids)
            ids[j,:length]=token.ids; typ[j,:length]=token.type_ids
            att[j,:length]=1; usable[j,:length]=np.equal(token.special_tokens_mask,0)
        H=model.run(['last_hidden_state'],{'input_ids':ids,'token_type_ids':typ,'attention_mask':att})[0]
        out[pick]=hidden_features(H,usable&(typ==0),usable&(typ==1))
    return out

def encode(stage,part,rows):
    start_time=time.monotonic()
    key=(load(part+'_query',ROOT/'nn_cache')[rows].astype(np.int64)<<32) | load(part+'_title',ROOT/'nn_cache')[rows].astype(np.int64)
    unique,inverse=np.unique(key,return_inverse=True)
    seen=np.zeros(len(unique),dtype=bool)
    np.save(DEST/(stage+'_key.npy'),unique)
    np.save(DEST/(stage+'_rows.npy'),rows)
    np.save(DEST/(stage+'_inverse.npy'),inverse.astype('int32'))
    by_key=np.lib.format.open_memmap(DEST/(stage+'_vectors.partial.npy'),mode='w+',dtype='float16',shape=(len(unique),WIDTH))
    # Future stages reuse already computed, precisely matching query/title pairs.
    for source in ['pilot','valid','early','test']:
        if stage==source: continue
        path=DEST/(source+'_vectors.npy')
        if not path.is_file(): continue
        saved=np.load(DEST/(source+'_key.npy'),mmap_mode='r')
        matches=np.searchsorted(saved,unique).clip(max=len(saved)-1)
        good=(saved[matches]==unique) & ~seen
        old=np.load(path,mmap_mode='r')
        positions=np.flatnonzero(good)
        for start in range(0,len(positions),20000):
            idx=positions[start:start+20000]; by_key[idx]=old[matches[idx]]
        seen |= good
    print(stage,len(rows),'rows',len(unique),'unique pairs;',seen.sum(),'cached',flush=True)
    model,tok=session()
    offset,count=0,0
    for df in pd.read_csv(ROOT/'data'/f'{part}.csv.gz',usecols=['query','title'],dtype=str,keep_default_na=False,chunksize=100000):
        a,b=np.searchsorted(rows,[offset,offset+len(df)])
        if b>a:
            codes,first=np.unique(inverse[a:b],return_index=True)
            take=~seen[codes]
            codes,first=codes[take],first[take]
            if len(codes):
                pick=rows[a:b][first]-offset
                q=df['query'].to_numpy()[pick]; t=df['title'].to_numpy()[pick]
                by_key[codes]=batched_pairs(q,t,model,tok)
                seen[codes]=True
                count+=len(codes)
        offset+=len(df)
        print(stage,'encoded',count,'read rows',offset,'sec',round(time.monotonic()-start_time,1),flush=True)
    assert seen.all() and len(by_key)==len(unique)
    by_key.flush()
    del by_key
    (DEST/(stage+'_vectors.partial.npy')).replace(DEST/(stage+'_vectors.npy'))
    print(stage,'completed',round(time.monotonic()-start_time,1),'sec',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['pilot','valid','early','test','refit'])
    stage=p.parse_args().stage
    if stage=='pilot':
        encode(stage,'train',pilot_rows())
    elif stage=='test':
        encode(stage,'test',np.flatnonzero(shortlist('test')))
    else:
        d=load('day_train')
        if stage=='valid':mask=d>=3
        elif stage=='early':mask=d==2
        else:
            g=load('g_train'); y=load('y_train'); pos=np.unique(g[y>0])
            mask=np.isin(g,np.sort(np.random.default_rng(20271221).choice(pos,round(len(pos)*7000/18957),replace=False)))
        encode(stage,'train',np.flatnonzero(shortlist('train') & mask))
