"""Generate leave-one-out textual consensus signals from each query's candidate set."""
import ctypes
import json
from pathlib import Path
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
TOKENS = ROOT / "nn_cache"
NAMES = [
    "ctx_peer_term_frequency", "ctx_peer_extra_term_frequency", "ctx_peer_extra_term_max",
    "ctx_top_quarter_term_frequency", "ctx_top_quarter_term_lift", "ctx_peer_term_pctr",
    "ctx_peer_term_fraction", "ctx_best_other_title_jaccard", "ctx_title_duplicate_count",
    "ctx_title_duplicate_fraction", "ctx_peer_term_price_difference", "ctx_peer_term_price_distance",
]

def load(path):
    return np.load(path, mmap_mode="r")

def build():
    so = CACHE / "context_features.so"
    src = ROOT / "context_features.cpp"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["g++", "-shared", "-fPIC", "-O3", "-std=c++17", str(src), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    integer = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    real = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    lib.consensus.argtypes = [ctypes.c_int]*4 + [integer]*5 + [real]*3
    lib.consensus.restype = None
    t = load(TOKENS / "title_words.npy")
    q = load(TOKENS / "query_words.npy")
    assert t.shape[1] <= 12
    vocab = int((TOKENS / "vocab_size").read_text())
    names = json.loads((CACHE / "names.json").read_text())
    (CACHE / "context_names.json").write_text(json.dumps(NAMES))
    for part in ["train", "test"]:
        source = load(CACHE / f"X_{part}.npy")
        p = source[:,names.index("pctr")].copy()
        pr = source[:,names.index("price")].copy()
        del source
        g = load(CACHE / f"g_{part}.npy")
        ti = load(TOKENS / f"{part}_title.npy")
        qi = load(TOKENS / f"{part}_query.npy")
        assert g.size==ti.size==qi.size==p.size
        target = CACHE / f"context_{part}.npy"
        stage = target.with_suffix(".partial")
        out = np.lib.format.open_memmap(stage, mode="w+", dtype=np.float32, shape=(g.size,len(NAMES)))
        lib.consensus(g.size, t.shape[1], q.shape[1], vocab, g, ti, qi, t, q, p, pr, out)
        print(part, out.shape, np.nanmean(out[:20000],axis=0), flush=True)
        out.flush()
        del out
        stage.replace(target)
if __name__=="__main__":
    build()
