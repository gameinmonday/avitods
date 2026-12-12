"""Paired independent replications of the original and price-pooled V2 DeepSets."""
from v89.peer import net,WINDOWS,ROOT,write,digest,np,argparse,json
OUT=ROOT/'results_v92/replicate'
SEEDS=(3141,2718,1618)
SPEC={'primary':'bag','seeds':list(SEEDS),'epochs':[3,4],'windows':WINDOWS,
 'hypothesis':'Test if the V89 standalone improvement repeats with three unseen initializations. Evaluate the new 3-seed ensembles alone and as equal partners for the existing frozen DeepSets. Main uses 50% old original net and 50% three new price nets. Matched control mixes original and original with the new seeds. Also mix all 12 predictors equally.',
 'training':'Same V2 schedule in paired branches. Only changed field in price branch is the redundant location group. New seeds, all feature shapes, widths and split assignments held equal.',
 'gate':'Positive early and D3 including >=3 parts and D4. Overall, late, weighted overall and weighted late positive vs V81. Stress before release.'}
def train(k):
    root=ROOT/WINDOWS[k]
    net.ROOT=ROOT if k=='day2' else root
    net.SEEDS=SEEDS
    out=OUT/k;out.mkdir(parents=True,exist_ok=True)
    mode='valid' if k=='late' else 'fold2' if k=='day2' else 'test'
    data=net.Split(mode)
    old=data.location.copy()
    for condition in ('original','price'):
        net.OUT=out/condition
        net.OUT.mkdir(parents=True,exist_ok=True)
        for j,seed in enumerate(SEEDS):
            if condition=='price':
                for part in old:
                    raw=np.load(root/f'cache/X_{part}.npy',mmap_mode='r')[:,1]
                    ids=1+np.floor(np.log(np.maximum(np.nan_to_num(raw),1.).astype(float))/np.log(1.6)+j/3).astype(np.int32)
                    ids[~(raw>0)]=0
                    data.location[part]=ids
            else:data.location=old.copy()
            net.fit_seed(data,seed,4,[3,4])
            print(k,condition,'seed',seed,'complete',flush=True)
        result=net.combine(data,[3,4])
        np.save(out/f'{condition}.npy',result)
    write(out/'run.json',dict(sha256={k:digest(out/f'{k}.npy') for k in ['original','price']},
                  active_train=len(data.active),predicted=len(result),stage=k))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('steps',nargs='+',choices=list(WINDOWS)+['freeze'])
    for k in p.parse_args().steps:
        design=dict(SPEC,sha256=digest(ROOT/'v92/seeds.py'),parent_sha256=digest(ROOT/'v2/neural_deepset.py'))
        if k=='freeze':
            write(OUT/'training.json',design)
        else:
            assert design==json.loads((OUT/'training.json').read_text())
            train(k)
