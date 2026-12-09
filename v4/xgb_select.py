"""Choose XGBoost settings inside each day-3 training-fold complement."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from evaluate import standardize_by_query
from v3.common import Rows,d3_metric,SHARES
from xgb_rank import fit_predict

OUT=HERE/'xgb'
VARIANTS=('ndcg','pairwise')

def select():
    rows=Rows('d3')
    metric,eligible,fold=d3_metric(rows)
    scores={name:rows.read_path(str(OUT/f'{name}_valid.npy')) for name in VARIANTS}
    scaled={name:standardize_by_query(rows.group,values) for name,values in scores.items()}
    choices=[]
    for f in [*range(5),None]:
        if f is None:
            base=rows.read_path(str(ROOT/'v3/final_valid.npy'))
            use=np.ones(len(fold),dtype=bool)
        else:
            base=np.load(ROOT/f'v3/selection/shortlist/inc_fold{f}.npy',mmap_mode='r')
            use=fold!=f
        z=standardize_by_query(rows.group,base)
        best=(-np.inf,None,None)
        for tag in VARIANTS:
            for w in SHARES:
                val=base if not w else scores[tag] if w==1 else (1-w)*z+w*scaled[tag]
                measured=metric.per_query(val)[eligible]
                ndcg=measured[use].mean()
                if ndcg>best[0]+1e-14:
                    best=(ndcg,tag,w)
        ndcg,tag,w=best
        choices.append(dict(fold=f,variant=tag,weight=w,training_ndcg=ndcg))
        if f is None:
            shutil.copyfile(OUT/f'{tag}_valid.npy',OUT/'family_valid.npy')
        else:
            np.save(OUT/f'family_fold{f}.npy',scores[tag])
    (OUT/'choice.json').write_text(json.dumps(choices,indent=2))
    print(choices,flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['select','early','test'])
    cli.add_argument('--threads',type=int,default=1)
    args=cli.parse_args()
    if args.stage=='select':
        select()
    else:
        chosen=json.loads((OUT/'choice.json').read_text())[-1]['variant']
        fit_predict(argparse.Namespace(variant=chosen,mode=args.stage,threads=args.threads))
        shutil.copyfile(OUT/f'{chosen}_{args.stage}.npy',OUT/f'family_{args.stage}.npy')
