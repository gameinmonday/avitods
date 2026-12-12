"""Check repeatability of two single-thread training runs, excluding timestamps."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from v231.tiny import ROOT, file_hash


def compare(first, second):
    a, b = [torch.load(p/'tiny.pt', map_location='cpu', weights_only=True) for p in (first, second)]
    assert a['spec']['settings'] == b['spec']['settings']
    assert a['spec']['settings']['threads'] == 1
    assert a['state_dict'].keys() == b['state_dict'].keys()
    report = dict(settings=a['spec']['settings'], tensors=len(a['state_dict']),
                  identical_tensors=sum(torch.equal(w, b['state_dict'][k]) for k, w in a['state_dict'].items()),
                  identical_calibration=a['spec']['calibration'] == b['spec']['calibration'])
    for filename in ['pred_test.npy', 'probs_test.npy']:
        left, right = first/filename, second/filename
        x, y = np.load(left), np.load(right)
        assert x.shape == y.shape and len(x) == 979632
        assert np.isfinite(x).all() and np.isfinite(y).all()
        report[filename] = dict(sha256=[file_hash(left), file_hash(right)],
                                mae=float(np.abs(x.astype(float)-y).mean()),
                                changed=int(np.count_nonzero(x != y)))
    print(json.dumps(report, indent=2))
    dest = ROOT / 'results_v231'
    dest.mkdir(exist_ok=True, parents=True)
    (dest/'repeat.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    args = parser.parse_args()
    compare(args.first, args.second)
