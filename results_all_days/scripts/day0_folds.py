"""Create and verify 2-fold held-out day-0 queries from the original CSV; join complete model scores."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import gzip
import hashlib
import json
import shutil

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "results_all_days"
WORK = DIR / "work"
DEST = DIR / "input/day0"
KEYS = ["search_id", "item_id"]
SPLIT = "sha256(search_id UTF-8).digest()[0] & 1; whole search held out; train opposite fold; days == 0"


def location(fold):
    return WORK / f"day0_fold{fold}"


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, value):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def prepare():
    # All fields are kept as strings, including zero-prefixed IDs and missing numerics.
    raw = ROOT / 'data/train.csv.gz'
    DEST.mkdir(parents=True, exist_ok=True)
    files = {}; positions = {}; staging = {}; seen = {}; stats = {}
    with ExitStack() as stack:
        for k in (0, 1):
            root = location(k)
            (root/'data').mkdir(parents=True, exist_ok=True)
            (root/'split').mkdir(exist_ok=True)
            for i, name in enumerate(('train', 'test', 'sample')):
                final = root/'data'/('sample_submission.csv' if name == 'sample' else f'{name}.csv.gz')
                partial = final.with_suffix(final.suffix+'.partial')
                files[k, name] = stack.enter_context(open(partial, 'w', newline='') if i == 2 else gzip.open(partial, 'wt', newline='', compresslevel=2))
                staging[k, name] = (partial, final)
                positions[k, name] = []
        for frame in pd.read_csv(raw, dtype=str, chunksize=80000, keep_default_na=False):
            day = frame.loc[frame.day.eq('0')]
            if not len(day): continue
            for key in day.search_id.unique():
                if key not in seen: seen[key] = hashlib.sha256(key.encode('utf-8')).digest()[0] & 1
            folds = day.search_id.map(seen).to_numpy()
            for k in (0, 1):
                for name, mask in [('train', folds != k), ('test', folds == k)]:
                    piece = day.loc[mask]
                    rows = piece.index.to_numpy(dtype=np.int64, copy=True)
                    header = not positions[k, name]
                    if name == 'test':
                        piece = piece.drop(columns=['target'])
                        piece[KEYS].assign(score=0).to_csv(files[k,'sample'],index=False,header=header)
                    piece.to_csv(files[k, name], index=False, header=header)
                    positions[k,name].append(rows)
    for tmp, final in staging.values(): tmp.replace(final)
    for k in (0,1):
        root = location(k)
        for name in ('train','test'):
            rows = np.concatenate(positions[k,name]); np.save(root/'split'/f'{name}_rows.npy',rows)
            assert np.all(np.diff(rows)>0)
        shutil.copyfile(ROOT/'data/pack_submission.py',root/'data/pack_submission.py')
        tr = pd.read_csv(root/'data/train.csv.gz',usecols=KEYS+['day','target'], dtype={'search_id':str, 'item_id':str}); te = pd.read_csv(root/'data/test.csv.gz',dtype=str,usecols=KEYS+['day']); sa = pd.read_csv(root/'data/sample_submission.csv',dtype=str,usecols=KEYS)
        assert set(tr.search_id).isdisjoint(te.search_id) and te[KEYS].equals(sa[KEYS]);assert tr.day.eq(0).all() and te.day.eq('0').all(); assert not te.duplicated(KEYS).any(); assert 'target' not in pd.read_csv(root/'data/test.csv.gz',nrows=0).columns
        stats[k] = {'train_rows':len(tr),'test_rows':len(te),'train_queries':int(tr.search_id.nunique()),'test_queries':int(te.search_id.nunique()),'training_label_counts':{str(x):int(y) for x,y in tr.target.value_counts().items()},'train_sha256':digest(root/'data/train.csv.gz'),'test_sha256':digest(root/'data/test.csv.gz')}
    for name in ('train','test'):
        opposite = 'test' if name=='train' else 'train'; assert np.array_equal(np.concatenate(positions[0,name]),np.concatenate(positions[1,opposite]))
    rows = np.concatenate([np.concatenate(positions[k,'test']) for k in (0,1)])
    folds = np.concatenate([np.full(len(np.concatenate(positions[k,'test'])),k,dtype='uint8') for k in (0,1)])
    order = np.argsort(rows); rows=rows[order];folds=folds[order]
    actual = np.flatnonzero(np.load(ROOT/'cache/day_train.npy',mmap_mode='r') == 0)
    assert np.array_equal(rows,actual) and len(rows)==len(np.unique(rows));np.save(DEST/'rows.npy',rows);np.save(DEST/'fold.npy',folds)
    report={'fold_rule':SPLIT,'original_source':'data/train.csv.gz','day':0,'rows':len(rows),'queries':len(seen),'folds':stats,'full_coverage_verified':True,'query_disjointness_verified':True};write_json(DEST/'split.json',report); print(json.dumps(report),flush=True)


def join(models):
    rows = np.load(DEST/'rows.npy');folds = np.load(DEST/'fold.npy')
    for alias,name in [('v2','v3/baseline_test.npy'),('v3','v3/final_test.npy'),('tiny','v6/tiny/pred_test.npy'),('integrated','v7/shortlist/pred_test.npy')]:
        if alias not in models: continue
        values={k:np.load(location(k)/name,mmap_mode='r') for k in (0,1)}
        result=np.empty(len(rows),dtype=np.result_type(*[a.dtype for a in values.values()]));
        for k,score in values.items():
            indexes=folds==k
            assert np.array_equal(rows[indexes],np.load(location(k)/'split/test_rows.npy')) and score.shape==(int(indexes.sum()),) and np.isfinite(score).all();result[indexes]=score
        tmp=DEST/(alias+'.tmp.npy');np.save(tmp,result);tmp.replace(DEST/(alias+'.npy'));print(alias,len(result),digest(DEST/(alias+'.npy')),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['prepare','join']);ap.add_argument('--models',nargs='+',choices=['v2','v3','tiny','integrated'],default=['v2','v3','tiny','integrated']);arg=ap.parse_args();prepare() if arg.stage=='prepare' else join(arg.models)
