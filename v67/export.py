"""Use three networks at the V15 cutoff, with the 1% blend and V59 context layers frozen."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from v28.common import ROOT,write,digest
from v20.export import export,OPTIONS,verify_formula,KEYS,TYPES,PackingReference,diff
from v59.export import restore as restore59,score as score59
from v6 import tiny
from v67.bag import OUT as BAG, SEEDS
from v67.vote import probabilities,swap
OUT=ROOT/'results_v67/vote'
def checkpoint(seed):
    ck=ROOT/f'v67/reference/vote/seed{seed}.pt'
    if ck.exists():return ck
    return BAG/f'seed{seed}/test.pt'
def freeze():
    spec=json.loads((BAG/'choice.json').read_text())
    assert spec['sha256']==digest(ROOT/'v67/vote.py')
    spec.update(selected='mean_cutoff',train_sha256=digest(ROOT/'v67/bag.py'),
                weights={str(seed):digest(checkpoint(seed)) for seed in SEEDS})
    if (OUT/'choice.json').exists():assert spec==json.loads((OUT/'choice.json').read_text())
    write(OUT/'choice.json',spec)
def score(b,base):
    v=score59(b,base)['affordable']
    old=ROOT/'results_v59/rediscovery/affordable/scores.npy'
    if old.is_file():np.testing.assert_array_equal(v,np.load(old))
    torch.set_num_threads(1)
    data=tiny.csv_data(ROOT/'data/test.csv.gz',None)
    heads=[probabilities(b.d)]
    np.testing.assert_array_equal(b.d.rows,np.arange(len(b.d.rows)))
    for seed in SEEDS:
        model,spec=tiny.load_checkpoint(checkpoint(seed))
        assert spec['settings']['seed']==seed and spec['parameters']==77835
        extra=tiny.predict_proba(model,spec,data)
        prior=BAG/f'seed{seed}/test.npy'
        if prior.exists():np.testing.assert_array_equal(extra,np.load(prior))
        heads.append(extra)
    del data
    np.testing.assert_array_equal(swap(b,b.v12,heads[:1],1),base)
    change=swap(b,b.v12,[np.mean(heads,axis=0)],1)-base
    new=v+change
    assert np.isfinite(new).all()
    assert np.all(np.add.reduceat((change!=0).astype(int),b.starts)<=3)
    keys=pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS]
    ref=PackingReference(keys)
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')[b.d.rows]
    moved=np.logical_or.reduceat(change!=0,b.starts)
    write(OUT/'vs_v59.json',dict(scores=int((new!=v).sum()),queries=int(moved.sum()),
        by_day={str(d):int((moved&(day[b.starts]==d)).sum()) for d in np.unique(day)},
        **diff(ref,ref.indices(v),ref.indices(new))))
    return {'mean_cutoff':new}
def restore():
    restore59()
    spec=json.loads(verify_formula('v67','vote').read_text())
    assert spec['train_sha256']==digest(ROOT/'v67/bag.py')
    for seed in SEEDS:assert digest(checkpoint(seed))==spec['weights'][str(seed)]
    OPTIONS['mean_cutoff']=(score,'v67','vote','mean_cutoff')
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--freeze',action='store_true',help='Freeze newly fitted additional networks in a research checkout before export.')
    if cli.parse_args().freeze:freeze()
    restore()
    export(['mean_cutoff'])
    path=OUT/'mean_cutoff/export.json'
    meta=json.loads(path.read_text())
    meta['source']='Frozen V59 including historical inventory, plus two extra V6 networks for the cutoff decision only'
    write(path,meta)
if __name__=='__main__':main()
