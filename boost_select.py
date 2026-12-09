"""Pick a LightGBM entry using day 3, then refit only its components."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from evaluate import PreparedNDCG, standardize_by_query

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'cache'
def load(name):
    return np.load(CACHE / (name + '.npy'), mmap_mode='r')

def combine(stage, candidates, group):
    if len(candidates) == 1:
        return load(f'pred_{candidates[0]}_{stage}')
    result = np.zeros(len(group),dtype=np.float64)
    for name in candidates:
        result += standardize_by_query(group,load(f'pred_{name}_{stage}'))
    return result / len(candidates)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    choice_file = CACHE / 'boost_choice.json'
    if args.final:
        candidates = json.loads(choice_file.read_text())['models']
        for name in candidates:
            params = json.loads((CACHE / f'{name}_params.json').read_text())
            command = [sys.executable,'-u',str(ROOT / 'boost.py'),'--mode','final',
                       '--method',params['method'],'--name',name,'--rounds',str(params['rounds']),
                       '--extras',*params['extras']]
            if params.get('smooth'):
                command.append('--smooth')
            subprocess.run(command,check=True)
        result = combine('test',candidates,load('g_test'))
        np.save(CACHE / 'pred_boost_test.npy',result)
        return
    valid = load('valid_mask')
    g = load('g_train')[valid]
    tune = load('day_train')[valid] == 3
    metric = PreparedNDCG(g[tune],load('item_train')[valid][tune],load('y_train')[valid][tune])
    methods = ('boost_smooth','boost_softfull','boost_cefull')
    options = [(m,) for m in methods] + [(methods[i],methods[j]) for i in range(len(methods)) for j in range(i)]
    scores = {}
    local = {m:standardize_by_query(g[tune],load(f'pred_{m}_valid')[tune]) for m in methods}
    for choice in options:
        scores[choice] = metric.mean(sum(local[n] for n in choice))
    print('day 3 scores',scores,flush=True)
    best = max(scores,key=scores.get)
    singles = max(options[:len(methods)],key=scores.get)
    # Prefer the simpler entry if their tuning difference is negligible.
    if scores[best] - scores[singles] < .0005:
        best = singles
    choice_file.write_text(json.dumps({'models':best,'day3':scores[best],
                                       'candidates':{'+'.join(k):v for k,v in scores.items()}}))
    np.save(CACHE / 'pred_boost_valid.npy', combine('valid',best,g))
    print('selected',best,scores[best],flush=True)

if __name__ == '__main__':
    main()
