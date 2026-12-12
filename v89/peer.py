"""Train V2 DeepSets with the redundant within-search location pool replaced by price competition."""
import argparse
from pathlib import Path
import json
import numpy as np
from v2 import neural_deepset as net
from v19.bench import ROOT,write,digest
OUT=ROOT/'results_v89/peer'
WINDOWS={'half0':'results_all_days/work/day0_fold0','half1':'results_all_days/work/day0_fold1',
         'day1':'all_days/work/day1','day2':'fold2','late':'.','test':'.'}
SPEC={'primary':'peer','idea':'In the supplied search slates all location codes are identical. The local pooled term duplicates the slate mean. Change only this pool to close substitutes, using log price windows with width log(1.6). Stagger their origin by one third for each seed to smooth the group edges. Separate missing price bucket. Reuse the same 3 seeds, train optimizer, EMA, final two epochs, and test-time averaging as V2. All training uses active past searches.',
      'windows':WINDOWS,'seeds':list(net.SEEDS),'epochs':[3,4],
      'controls':'Main preserves the existing total weight of DeepSets and gives half to its new predictions. Full replacement and balloting-only controls. Compare standalone and full-stack with updated hard16 normalization and frozen contextual corrections.',
      'gate':'Positive early, D3 with at least 3 winning folds, D4, pooled and late unweighted and shifted versus V81. Stress before release.'}
def train(k):
    root=ROOT/WINDOWS[k]
    net.ROOT=ROOT if k=='day2' else root
    out=OUT/k;out.mkdir(parents=True,exist_ok=True)
    net.OUT=out
    mode='valid' if k=='late' else 'fold2' if k=='day2' else 'test'
    data=net.Split(mode)
    info={}
    for part,old in data.location.items():
        starts=data.starts[part]
        assert np.all(np.minimum.reduceat(old,starts)==np.maximum.reduceat(old,starts))
        info[part]={'queries':int(len(starts)),'rows':int(len(old))}
    for j,seed in enumerate(net.SEEDS):
        for part in data.location:
            raw=np.load(root/f'cache/X_{part}.npy',mmap_mode='r')[:,1]
            ids=1+np.floor(np.log(np.maximum(np.nan_to_num(raw),1.).astype(float))/np.log(1.6)+j/3).astype(np.int32)
            ids[~(raw>0)]=0
            data.location[part]=ids
        net.fit_seed(data,seed,4,[3,4])
        print(k,'seed',seed,'complete',flush=True)
    result=net.combine(data,[3,4])
    np.save(out/'pred.npy',result)
    write(out/'run.json',dict(input=info,active_train=len(data.active),predicted=len(result),sha256=digest(out/'pred.npy'),stage=k))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('steps',nargs='+',choices=list(WINDOWS)+['freeze'])
    for k in p.parse_args().steps:
        design=dict(SPEC,sha256=digest(ROOT/'v89/peer.py'),parent_sha256=digest(ROOT/'v2/neural_deepset.py'))
        if k=='freeze':
            write(OUT/'training.json',design)
        else:
            assert design==json.loads((OUT/'training.json').read_text())
            train(k)
