"""Rebuild the frozen text challenger from raw test query/title and V3 and tiny test scores."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT),str(ROOT/'v3')]
from evaluate import blend_scores
from v3.release import PackingReference,KEYS,TYPES
from v8.pack_candidate import changed_sets,pack_candidate
from v9.text_features import prepare

OUT=ROOT/'results_v9/text'

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    t = time.monotonic()
    evidence = OUT if (OUT / 'confirmation.json').is_file() else HERE / 'reference/text'
    frozen = json.loads((evidence / 'freeze.json').read_text())
    confirm = json.loads((evidence / 'confirmation.json').read_text())
    w = frozen['chosen_weight']
    if w!=confirm['weight'] or frozen['recipe_sha256']!=sha(HERE/'text_recipe.json'): raise ValueError('Recipe does not match the precommitted text experiment')
    prepare('test')
    group=np.load(ROOT/'cache/g_test.npy',mmap_mode='r');v3=np.load(ROOT/'v3/final_test.npy',mmap_mode='r');tiny=np.load(ROOT/'v6/tiny/pred_test.npy',mmap_mode='r');phrase=np.load(OUT/'phrase_test.npy',mmap_mode='r')
    incumbent=blend_scores(group,v3,tiny,.01);candidate=incumbent+w*phrase
    folder=OUT/'submission';folder.mkdir(exist_ok=True,parents=True);path=folder/'scores.npy';partial=folder/'scores.partial.npy';np.save(partial,candidate);partial.replace(path)
    ref=PackingReference(pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS]);old=ROOT/'results_v7/fixed01/submission-top10.txt'
    # The published 99/1 TXT is optional. Its first ten positions can also be
    # calculated directly from the original candidate keys and incumbent scores.
    before = ref.verify(old, incumbent) if old.is_file() else ref.indices(incumbent)
    baseline_sha = sha(old) if old.is_file() else None
    release=pack_candidate(path,folder);after=ref.verify(folder/'submission-top10.txt',candidate);diff=before!=after
    release['candidate']='v9_text'
    release['frozen_score_recipe']={'baseline':'99% V3 + 1% tiny','residual_weight':w,'spec_sha256':frozen['recipe_sha256']}
    (folder/'export.json').write_text(json.dumps(release,indent=2)+'\n')
    comparison={'baseline':'99% V3 + 1% tiny','baseline_packed_sha256':baseline_sha,'candidate_packed_sha256':release['packed_sha256'],'frozen_residual_weight':w,'queries':len(ref.top_starts),'rows':len(group),'positions':len(after),'changed_top1':int(np.count_nonzero(diff[ref.top_starts])),'changed_top10_order':int(np.count_nonzero(np.logical_or.reduceat(diff,ref.top_starts))),'changed_top10_set':int(changed_sets(before,after,ref.top_starts)),'changed_positions':int(np.count_nonzero(diff)),'elapsed_seconds':round(time.monotonic()-t,3)}; (folder/'comparison_99_1.json').write_text(json.dumps(comparison,indent=2)+'\n');print(json.dumps(comparison,indent=2))

if __name__=='__main__':main()
