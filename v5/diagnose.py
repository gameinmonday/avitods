"""Describe first-stage candidate coverage and held-out changes on identical day-3 searches."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from v3.common import Rows,d3_metric
from v5.tail_challenger import proxy_rank


def main():
    rows=Rows('d3')
    metric,eligible,fold=d3_metric(rows)
    pct=rows.features('X',['pctr_pct'])[:,0]
    lex,tri=rows.features('relative',['txt_idf_prefix_query_coverage_pct','txt_trigram_jaccard_pct']).T
    sem=rows.features('pretrained',['navec_maxsim_pct'])[:,0]
    rank=proxy_rank(rows.group,pct,lex,tri,sem)
    inside=rank<=16
    y=metric.y
    upper=metric.per_query(np.where(inside,y.astype(float),-1.0))[eligible]
    inside_positive=np.maximum.reduceat(inside&(y>0),metric.starts)[eligible]
    n_clicks=int(np.sum(y==1));n_contacts=int(np.sum(y==3))
    subset={
        'all':np.full(eligible.sum(),True),
        'number_in_query':rows.features('text',['txt_query_numbers'])[metric.starts,0][eligible]>0,
        'no_number':rows.features('text',['txt_query_numbers'])[metric.starts,0][eligible]==0,
        'at_least_one_viewed_candidate':np.maximum.reduceat(rows.features('X',['seen_item'])[:,0]>0,metric.starts)[eligible],
        'all_candidates_fresh':~np.maximum.reduceat(rows.features('X',['seen_item'])[:,0]>0,metric.starts)[eligible],
        'at_least_one_contact':np.maximum.reduceat(y==3,metric.starts)[eligible],
        'click_only':~np.maximum.reduceat(y==3,metric.starts)[eligible],
    }
    ref=np.zeros(len(fold)); ids=metric.group_ids[eligible]
    for i in range(5):
        anchor=np.load(ROOT/f'v3/selection/shortlist/inc_fold{i}.npy',mmap_mode='r')
        mask=fold==i; ref[mask]=metric.per_query(anchor)[eligible][mask]
    report={'eligible':int(eligible.sum()),'first_stage':{'queries_without_action_in_shortlist':int(np.sum(~inside_positive)),
        'click_only_items_total':n_clicks,'click_only_items_outside':int(np.sum((y==1)&~inside)),
        'contact_items_total':n_contacts,'contact_items_outside':int(np.sum((y==3)&~inside)),
        'oracle_ndcg_if_only_shortlist_ranked':float(upper.mean())},'subgroups':{}}
    out=ROOT/'v5/selection'
    arrays={}
    for file in sorted(out.glob('*/day3_oof.csv.gz')):
        frame=pd.read_csv(file).set_index('query_index').loc[ids]
        if not np.array_equal(frame['fold'],fold): raise ValueError(f'Query fold mismatch in {file}')
        arrays[file.parent.name]=np.asarray(frame['candidate']-frame['incumbent'])
    for key,sel in subset.items():
        report['subgroups'][key]={'queries':int(sel.sum()),'v3_oof':float(ref[sel].mean()),'candidate_minus_incumbent':{
            model:float(d[sel].mean()) for model,d in arrays.items()}}
    (out/'diagnosis.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
