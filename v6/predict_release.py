"""Recompute the two V6 prediction arrays from the exact released model weights."""
import argparse
import json
import torch
import numpy as np
from pathlib import Path
from v6.tiny import load_checkpoint, csv_data, predict_proba, expected_gain
from hashlib import file_digest
ROOT=Path(__file__).resolve().parents[1]
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare',type=Path,help='Optional retrained tiny output directory.')
    args=parser.parse_args()
    torch.set_num_threads(2)
    weights=ROOT/'v6/reference/tiny.pt'
    with weights.open('rb') as f:
        if file_digest(f,'sha256').hexdigest()!='d512fa26a216515e534ec318c9e4ee83985fb469e035295bb399f47698cc64d0':
            raise ValueError('Unexpected V6 model hash')
    model,spec=load_checkpoint(weights)
    data=csv_data(ROOT/'data/test.csv.gz',None)
    probs=predict_proba(model,spec,data,None)
    out=ROOT/'v6/tiny'
    out.mkdir(exist_ok=True,parents=True)
    np.save(out/'probs_test.npy',probs)
    np.save(out/'pred_test.npy',expected_gain(probs))
    if args.compare:
        metrics={}
        for name in ('pred_test.npy','probs_test.npy'):
            first=np.load(out/name)
            second=np.load(args.compare/name)
            if first.shape!=second.shape or not np.isfinite(second).all():
                raise ValueError('Retrained forecast is missing or invalid')
            delta=np.abs(first.astype(float)-second)
            metrics[name]=dict(exact=bool(np.array_equal(first,second)),changed=int(np.count_nonzero(delta)),
                               mae=float(np.mean(delta)),max_abs=float(np.max(delta)))
        (out/'training_comparison.json').write_text(json.dumps(metrics,indent=2)+'\n')
        print('V6 training comparison',metrics,'The export uses the published V6 checkpoint.',flush=True)
if __name__=='__main__':main()
