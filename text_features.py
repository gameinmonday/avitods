"""Generate unsupervised search/title matching features in the input CSV's row order."""
import ctypes
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
NAMES = [
    "query_len", "title_len", "query_words", "title_words", "title_caps_frac",
    "title_cyr_frac", "title_digit_frac", "query_cyr_frac", "literal_query_coverage",
    "stem_query_coverage", "stem_title_precision", "idf_stem_query_coverage",
    "idf_prefix_query_coverage", "ordered_stem_coverage", "first_title_word_matches",
    "first_query_word_position", "long_word_matches", "contains_flat_query",
    "equals_flat_query", "all_query_words", "trigram_query_coverage",
    "trigram_title_precision", "trigram_jaccard", "query_numbers",
    "title_numbers", "number_coverage", "model_coverage", "title_new",
    "title_original", "title_set", "title_parts", "title_stock_delivery",
]

def initialize():
    native = CACHE / "text_kernel.so"
    source = ROOT / "text_kernel.cpp"
    if not native.exists() or native.stat().st_mtime < source.stat().st_mtime:
        subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(source), "-o", str(native)], check=True)
    lib = ctypes.CDLL(str(native))
    lib.batch.argtypes = [ctypes.c_char_p, ctypes.c_size_t, np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")]
    lib.batch.restype = ctypes.c_int
    lib.corpus_fit.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.corpus_fit.restype = None
    # Fit IDF only on unlabeled titles from train. Input is sorted by hashed search ID.
    frame = pd.read_csv(ROOT / "data/train.csv.gz", nrows=300_000, usecols=["title", "day"], keep_default_na=False, dtype={"title":str})
    frame = frame.loc[frame.day <= 2].head(150_000)
    assert len(frame) == 150_000
    buf = ("\0".join(frame.title) + "\0").encode()
    lib.corpus_fit(buf, len(buf))
    return lib

def header(file, count):
    np.lib.format.write_array_header_1_0(file, dict(descr="<f4", fortran_order=False, shape=(count, len(NAMES))))

def transform(split, lib):
    path = CACHE / f"text_{split}.npy"
    stage = path.with_suffix(".partial")
    rows = 0
    with stage.open("wb") as stream:
        header(stream, 0)
        data_offset = stream.tell()
        for d in pd.read_csv(ROOT / f"data/{split}.csv.gz", usecols=["query", "title"], keep_default_na=False, dtype=str, chunksize=75_000):
            pairs = [q + "\0" + t for q, t in zip(d["query"], d["title"])]
            buf = ("\0".join(pairs) + "\0").encode()
            out = np.empty((len(d), len(NAMES)), dtype=np.float32)
            actual = lib.batch(buf, len(buf), out)
            if actual != len(d):
                raise ValueError(f"{actual} transformed pairs for {len(d)} input rows")
            out.tofile(stream)
            rows += len(d)
            if rows % 300_000 == 0:
                print(split, rows, flush=True)
        stream.seek(0)
        header(stream, rows)
        assert stream.tell() == data_offset
    stage.replace(path)
    print(split, rows, path, flush=True)

if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    (CACHE / "text_names.json").write_text(json.dumps(["txt_" + name for name in NAMES]))
    lib = initialize()
    for split in ("train", "test"):
        transform(split, lib)
