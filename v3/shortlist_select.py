"""Cross-fit the two shortlist configurations as one family of rerankers."""
import json
from pathlib import Path
import sys
import numpy as np
from common import Rows, d3_metric, SHARES, SELECT, FOLDS
from shortlist import rerank
from evaluate import standardize_by_query

HERE=Path(__file__).resolve().parent
OUT=HERE/'shortlist'
TAGS=('hard16','sampled22')

def choose():
    rows=Rows('d3')
    metric,eligible,fold=d3_metric(rows)
    raw={}
    for tag in TAGS:
        score=np.load(OUT/f'{tag}_raw_valid.npy',mmap_mode='r')[rows.score_idx]
        ix=np.flatnonzero(np.isfinite(score))
        raw[tag]=(ix,score[ix])
    records=[]
    for f in [*range(FOLDS),None]:
        if f is None:
            base=rows.read_path(str(HERE/'baseline_valid.npy'))
            use=np.ones(len(fold),dtype=bool)
        else:
            base=np.load(SELECT/f'baseline_fold{f}.npy',mmap_mode='r')
            use=fold!=f
        b=standardize_by_query(rows.group,base)
        best=(-np.inf,None,None,None)
        for tag in TAGS:
            ix,rr=raw[tag]; cand=rerank(base,rr,ix,rows.group)
            c=standardize_by_query(rows.group,cand)
            for w in SHARES:
                value=base if w==0 else cand if w==1 else (1-w)*b+w*c
                metric_values=metric.per_query(value)[eligible]
                ndcg=metric_values[use].mean()
                if ndcg>best[0]+1e-14:
                    best=(ndcg,tag,w,cand)
        ndcg,tag,weight,score=best
        records.append(dict(fold=f,variant=tag,weight=weight,training_ndcg=ndcg))
        if f is not None: np.save(OUT/f'family_fold{f}.npy',score)
        else:
            valid=Rows('valid')
            base_all=valid.read_path(str(HERE/'baseline_valid.npy'))
            raw_all=np.load(OUT/f'{tag}_raw_valid.npy',mmap_mode='r')
            ix=np.flatnonzero(np.isfinite(raw_all))
            np.save(OUT/'family_valid.npy',rerank(base_all,raw_all[ix],ix,valid.group))
    (OUT/'family_choice.json').write_text(json.dumps(records,indent=2))
    print(records,flush=True)

if __name__=='__main__':
    choose()
