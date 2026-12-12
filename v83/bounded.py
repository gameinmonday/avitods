"""Replay V83 with bounded gathers from the full three-million-row memory maps."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import ctypes
import gc
import gzip
import hashlib
import json
import mmap
from pathlib import Path
import resource
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from v19 import bench


def bounded_gather(b,block='X',directory='cache'):
    part='test' if b.d.name=='test' else 'train'
    source=np.load(ROOT/directory/f'{block}_{part}.npy',mmap_mode='r')
    rows=b.d.rows
    out=np.empty((len(rows),*source.shape[1:]),dtype=source.dtype)
    for lo in range(0,len(rows),16384):
        hi=min(len(rows),lo+16384)
        out[lo:hi]=source[rows[lo:hi]]
        source._mmap.madvise(mmap.MADV_DONTNEED)
    return out


def main():
    # Historical stages import this common raw-feature accessor by name. Install
    # the equivalent chunked gather before importing the ranking stages, so every
    # consumer gets the same array without retaining the whole source mapping.
    bench.array=bounded_gather
    from v83 import median_pairs as e
    gc.collect();ctypes.CDLL(None).malloc_trim(0)
    dest=e.OUT/'per_query.csv.gz'
    def table_hash():
        with gzip.open(dest,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    prior=table_hash() if dest.exists() else None
    e.selfcheck();e.experiment('v83/median_pairs.py',e.SPEC,e.variants,e.OUT);e.compare(e.OUT,e.NAMES);e.report()
    final=table_hash()
    if prior and prior!=final:raise ValueError('Different table from original frozen calculation')
    record={'uncompressed_query_table_sha256':final,'agrees_with_existing_full_gather':True if prior else None,
            'max_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    bench.write(e.OUT/'resource_check.json',record);print(record,flush=True)


if __name__=='__main__':main()
