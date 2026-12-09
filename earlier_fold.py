"""Materialize earlier train and held-out search days for the frozen pipeline."""
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
cache=ROOT/'cache'
fold=ROOT/'fold2'
def x(name): return np.load(cache/(name+'.npy'),mmap_mode='r')
def main():
    (fold/'cache').mkdir(parents=True,exist_ok=True)
    (fold/'data').mkdir(exist_ok=True)
    day=x('day_train')
    for split,mask in [('train',day<2),('test',day==2)]:
        for key in ['X','day','g','item','y']:
            arr=x(key+'_train')[mask]
            if key=='g':
                arr=np.unique(arr,return_inverse=True)[1].astype('int32')
            np.save(fold/'cache'/(key+'_'+split+'.npy'),arr)
        (fold/'cache'/'names.json').write_bytes((cache/'names.json').read_bytes())
    for split,mask in [('train',day<2),('test',day==2)]:
        np.save(fold/'cache'/('history_'+split+'.npy'),x('history_train')[mask])
    (fold/'cache'/'history_names.json').write_bytes((cache/'history_names.json').read_bytes())
    np.save(fold/'cache'/'valid_mask.npy',np.zeros((day<2).sum(),dtype=bool))
    # Preserve the source byte representation of prices, strings and identifiers.
    # Pandas chunks also handle quoted multiline title/query fields correctly.
    headers={}
    counts={'train':0,'test':0}
    out={s:gzip.open(fold/'data'/(s+'.partial.gz'),'wt',encoding='utf-8',newline='',compresslevel=1) for s in counts}
    for frame in pd.read_csv(ROOT/'data/train.csv.gz',chunksize=100000,dtype=str,keep_default_na=False):
        dd=frame.day.astype('int8')
        for s,select in [('train',dd<2),('test',dd==2)]:
            selected=frame.loc[select]
            if s=='test': selected=selected.drop(columns='target')
            selected.to_csv(out[s],header=s not in headers,index=False)
            counts[s]+=len(selected)
            headers[s]=True
    for s,stream in out.items():
        stream.close()
        (fold/'data'/(s+'.partial.gz')).replace(fold/'data'/(s+'.csv.gz'))
    print(counts,flush=True)
if __name__=='__main__': main()
