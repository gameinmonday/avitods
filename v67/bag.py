"""Train independent V6 checkpoints for the original forward windows and compare an uncertainty-aware cutoff."""
from pathlib import Path
import argparse
import numpy as np
import torch
from v6 import tiny
from v19.bench import ROOT,write
OUT=ROOT/'results_v67/bag'
SEEDS=[67031,67049]
def train(seed,full=False):
    if seed not in SEEDS:raise ValueError(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tiny.DEFAULTS['seed']=seed
    folder=OUT/f'seed{seed}';folder.mkdir(exist_ok=True,parents=True)
    data=tiny.csv_data(ROOT/'data/train.csv.gz',ROOT/'v6/tiny/cache')
    day=data.day
    if full:
        ck=folder/'test.pt'
        tiny.train_checkpoint(data,np.ones(len(day),bool),ck,threads=1)
        model,spec=tiny.load_checkpoint(ck)
        test=tiny.csv_data(ROOT/'data/test.csv.gz',None)
        np.save(folder/'test.npy',tiny.predict_proba(model,spec,test))
        return
    prediction=np.full((len(day),3),np.nan,np.float32);meta={}
    for stage in ['half0','half1','day1','day2','late']:
        if stage.startswith('half'):
            path=ROOT/f'results_all_days/work/day0_fold{stage[-1]}/split'
            train_ix=np.load(path/'train_rows.npy')
            ix=np.load(path/'test_rows.npy')
            allowed=np.zeros(len(day),bool);allowed[train_ix]=True
            assert np.all(day[ix]==0) and np.all(day[train_ix]==0)
        else:
            d=3 if stage=='late' else int(stage[-1])
            allowed=day<d
            ix=np.flatnonzero(day>=d if d==3 else day==d)
        ck=folder/f'{stage}.pt'
        assert not allowed[ix].any() and np.all(np.isnan(prediction[ix]))
        if not ck.exists():tiny.train_checkpoint(data,allowed,ck,threads=1)
        model,spec=tiny.load_checkpoint(ck)
        assert spec['settings']['seed']==seed
        prediction[ix]=tiny.predict_proba(model,spec,data,ix)
        meta[stage]=dict(seed=seed,train=int(allowed.sum()),held_out=len(ix),params=spec['parameters'])
        print(stage,meta[stage],flush=True)
    assert np.isfinite(prediction).all()
    np.save(folder/'train.npy',prediction);write(folder/'schedule.json',meta)
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('seed',type=int);cli.add_argument('--full',action='store_true')
    args=cli.parse_args();train(args.seed,args.full)
