"""Fit a symmetric-tree query-softmax ranker with an initial pCTR prior."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from catboost import CatBoostRanker, Pool
from boost import FeatureBlocks, active_indices, group_sizes
from evaluate import PreparedNDCG

ROOT = Path(__file__).resolve().parent
cache = ROOT / 'cache'
def read(key): return np.load(cache/(key+'.npy'),mmap_mode='r')

def prior(rows, features):
    z=rows[:,features.names.index('pctr_z')]
    return .33*np.nan_to_num(z).clip(-4,4)

def fit(final, extras):
    y=read('y_train')
    g=read('g_train')
    ds=read('day_train')
    vm=read('valid_mask')
    raw=np.arange(len(y)) if final else np.flatnonzero(~vm)
    idx,sizes,idcg=active_indices(y[raw],group_sizes(g[raw]))
    rows=raw[idx]
    feat=FeatureBlocks(cache,'train',extras)
    x=feat.gather(rows)
    pool=Pool(x, label=(y[rows]/np.repeat(idcg,sizes)).astype('float32'),
              group_id=g[rows],baseline=prior(x,feat),feature_names=feat.names)
    del x
    params_path=cache/'cat_candidate.json'
    rounds=json.loads(params_path.read_text())['rounds'] if final else 180
    model=CatBoostRanker(loss_function='QuerySoftMax',iterations=rounds,depth=6,learning_rate=.055,
                         l2_leaf_reg=12,rsm=.8,bootstrap_type='Bernoulli',subsample=.83,
                         border_count=48, thread_count=int(os.getenv("CAT_THREADS", "3" if final else "1")),random_seed=74,allow_writing_files=False,
                         verbose=40)
    model.fit(pool)
    del pool
    def predict(source,rows,ntree):
        f=FeatureBlocks(cache,source,extras)
        dest=np.empty(len(rows),dtype=np.float32)
        for start in range(0,len(rows),65000):
            select=rows[start:start+65000]
            bx=f.gather(select)
            dest[start:start+len(select)]=model.predict(bx,ntree_end=ntree,thread_count=1)+prior(bx,f)
        return dest
    if not final:
        tune_rows=np.flatnonzero(ds[vm]==3)
        real=np.flatnonzero(ds==3)
        metric=PreparedNDCG(g[real],read('item_train')[real],y[real])
        f=FeatureBlocks(cache,'valid',extras)
        x=f.gather(tune_rows)
        initial=prior(x,f)
        candidates={}
        for i,pred in enumerate(model.staged_predict(x,eval_period=20,thread_count=1),1):
            candidates[20*i]=metric.mean(initial+pred)
        print(candidates,flush=True)
        chosen=max(candidates,key=candidates.get)
        params_path.write_text(json.dumps({'rounds':chosen,'day3':candidates[chosen],'extras':extras,'scores':candidates}))
        vals=predict('valid',np.arange(vm.sum()),chosen)
        np.save(cache/'pred_cat_valid.npy',vals)
    else:
        vals=predict('test',np.arange(len(read('g_test'))),rounds)
        np.save(cache/'pred_cat_test.npy',vals)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--final',action='store_true')
    p.add_argument('--extras',nargs='*',default=['text','history','relative','context'])
    args=p.parse_args()
    fit(args.final,args.extras)
