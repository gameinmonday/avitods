"""Evaluate frozen day-3 recipes on the prior day-2 fold, trained on days 0 and 1."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, paired_delta
from v2.ensemble import Split, write_json
from v3.common import mixture


def verify_keys():
    fields = ['search_id', 'item_id']
    dtypes = {key: 'string' for key in fields}
    source = pd.read_csv(ROOT / 'data/train.csv.gz', usecols=fields + ['day'], dtype=dtypes,
                         keep_default_na=False, chunksize=180000)
    early = pd.read_csv(ROOT / 'fold2/data/test.csv.gz', usecols=fields,
                        dtype=dtypes, keep_default_na=False)[fields]
    offset = 0
    for chunk in source:
        part = chunk.loc[chunk.day == 2, fields].reset_index(drop=True)
        subset = early.iloc[offset:offset+len(part)].reset_index(drop=True)
        if not part.equals(subset):
            raise ValueError('Day-2 prediction keys do not match the baseline row order')
        offset += len(part)
    if offset != len(early):
        raise ValueError('Day-2 row count differs from the baseline')
    return offset


def audit(weight, integrated):
    count = verify_keys()
    split = Split('early')
    metric = PreparedNDCG(split.group, split.item, split.y)
    active = metric.ideal > 0
    base = np.load(ROOT/'v3/final_early.npy')
    micro = np.load(ROOT/'v6/tiny/pred_early.npy')
    if not (len(base) == len(micro) == count):
        raise ValueError('Missing predictions for day 2')
    ref = metric.per_query(base)[active]
    def summary(scores):
        values = metric.per_query(scores)[active]
        return {'ndcg':float(values.mean()), 'paired_vs_v3':paired_delta(values,ref)}
    report = {'day':2,'training_days':[0,1],'previously_audited':True,
              'rows':count,'eligible_queries':int(active.sum()),'v3':float(ref.mean()),
              'tiny':summary(micro),'forced_share_frozen_on_day3':weight,
              'fixed_blend':summary(mixture(split.group,base,micro,weight)),
              'fixed_weight_grid':{str(w):summary(mixture(split.group,base,micro,w))
                                   for w in (0.01,0.025,0.05,0.10,0.20)}}
    if integrated:
        report['integrated'] = summary(np.load(integrated))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weight', type=float, required=True)
    parser.add_argument('--integrated', type=Path, help='Complete day-2 shortlist variant predictions')
    args = parser.parse_args()
    if not 0 < args.weight <= 1:
        parser.error('Positive frozen micro share required')
    report = audit(args.weight, args.integrated)
    out = ROOT/'results_v7'
    out.mkdir(exist_ok=True)
    write_json(out/'day2.json', report)
    print(json.dumps(report,indent=2))
