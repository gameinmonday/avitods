"""Reproduce the primary V79 test score and validate the organizer's packed output against V67."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import hashlib
import io
import json
import numpy as np
import pandas as pd
from v20.export import OPTIONS, export, verify_formula, KEYS, TYPES, PackingReference, diff
from v67.export import restore as restore67, score as score67
from v79.price_anchor import ROOT, OUT, NAMES, corrections, write

MODEL=NAMES[0]
PRIOR=ROOT/'results_v67/vote/mean_cutoff'
V67_SCORES='1f93005f0677d45425410dc34740a560a50f9c04e01c5c89d731615230c90c2a'
V67_PACKED='5d966ccca5b5c08cf8e87778cb68c67b25cfb45912a4cbd5de6ebece8a927a9f'


def filehash(path):
    with path.open('rb') as s:
        return hashlib.file_digest(s,'sha256').hexdigest()


def load67(b,base):
    cached=PRIOR/'scores.npy'
    if cached.is_file():
        if filehash(cached)!=V67_SCORES:raise ValueError('Archived V67 scores differ from its frozen release')
        old=np.load(cached,mmap_mode='r')
    else:
        old=score67(b,base)['mean_cutoff']
        serialized=io.BytesIO(); np.save(serialized,old,allow_pickle=False)
        if hashlib.sha256(serialized.getbuffer()).hexdigest()!=V67_SCORES:
            raise ValueError('Reconstructed V67 scores differ from the frozen release')
    np.testing.assert_array_equal(b.d.rows,np.arange(len(old)))
    return old


def score(b,base):
    old=load67(b,base)
    a=np.load(ROOT/'cache/X_test.npy',mmap_mode='r')
    updates,coverage=corrections(b.d.group,a)
    new=old+updates[:,0];del updates
    if not np.isfinite(new).all(): raise ValueError('Invalid V79 test predictions')
    # The exported V79 comparison must work even if a clean replay has no saved V67 output.
    keys=pd.read_csv(ROOT/'data/test.csv.gz',usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS]
    ref=PackingReference(keys); prior=ref.indices(old)
    if (PRIOR/'submission-top10.txt').exists():
        previous=PRIOR/'submission-top10.txt'
        if filehash(previous)!=V67_PACKED:raise ValueError('Published V67 file has unexpected SHA-256')
        np.testing.assert_array_equal(ref.verify(previous,old),prior)
    else:
        from data.pack_submission import pack_submission
        if hashlib.sha256(pack_submission(keys.assign(score=old)).encode('ascii')).hexdigest()!=V67_PACKED:
            raise ValueError('Reconstructed V67 packed data has unexpected SHA-256')
    impact=diff(ref,prior,ref.indices(new))
    moved=np.logical_or.reduceat(old!=new,b.starts)
    day=np.load(ROOT/'cache/day_test.npy',mmap_mode='r')[b.starts]
    write(OUT/'vs_v67.json',dict(prior_packed_sha256=V67_PACKED,prior_scores_sha256=V67_SCORES,
                                coverage=coverage,changed_scores=int(np.count_nonzero(old!=new)),affected_searches=int(moved.sum()),
                                affected_searches_by_day={str(i):int((moved&(day==i)).sum()) for i in np.unique(day)},**impact))
    return {MODEL:new}


def restore():
    restore67()
    verify_formula('v79','price_anchor')
    OPTIONS[MODEL]=(score,'v79','price_anchor',MODEL)


def main():
    restore(); export([MODEL])
    dest=OUT/MODEL
    receipt=json.loads((dest/'export.json').read_text());impact=json.loads((OUT/'vs_v67.json').read_text())
    receipt.update(source='Frozen V67 plus V79 recent-budget correction, using only features supplied at test time.',
                   vs_v67=impact,score_vector_sha256=filehash(dest/'scores.npy'))
    if receipt['packed_sha256']!=filehash(dest/'submission-top10.txt'): raise ValueError('Packed artifact checksum mismatch')
    write(dest/'export.json',receipt)
    print('V79 release',receipt['packed_sha256'],receipt['packed_bytes'],'bytes',impact,flush=True)


if __name__=='__main__': main()
