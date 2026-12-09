"""Buyer preference among candidates and prices of close substitutes within a search."""
import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import numpy as np

HERE=Path(__file__).resolve().parent
NAMES=[
    "substitute_max_title_similarity","substitute_log_similar_count","substitute_neighbor_mass",
    "substitute_mean_pctr","substitute_pctr_gap","substitute_log_price_gap",
    "substitute_cheaper_fraction","substitute_max_dominating_similarity","viewed_max_title_similarity",
    "viewed_recency_title_similarity","viewed_price_delta","viewed_nearest_price_distance",
    "viewed_same_logcat_affinity","logical_category_candidate_share","user_budget_distance_percentile",
    "pctr_gap_to_more_affordable_matches","pctr_query_price_slope","pctr_query_age_slope",
    "pctr_price_age_residual","viewed_nearest_similarity_ratio",
]
BASE_COLUMNS=["pctr","price","price_vs_user_logcat_median_7d","item_age_days","item_age_days_z",
              "price_z","pctr_z","user_item_hours_since_view","user_item_views_7d",
              "user_logcat_views_7d","user_logcat_hours_since_view"]
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=HERE.parent)
    args=parser.parse_args()
    base=args.root/"cache"
    tokens=args.root/"nn_cache"
    dest=args.root/"v2"/"cache"
    dest.mkdir(parents=True,exist_ok=True)
    libfile=dest/"history_context.so"
    subprocess.run(["g++","-shared","-fPIC","-O3","-std=c++17",str(HERE/"history_context.cpp"),"-o",str(libfile)],check=True)
    lib=ctypes.CDLL(str(libfile))
    integer=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    real=np.ctypeslib.ndpointer(np.float32,flags="C_CONTIGUOUS")
    lib.build_context.argtypes=([ctypes.c_int]*6)+([integer]*6)+([real]*2)
    lib.build_context.restype=None
    def load(f):
        return np.load(f,mmap_mode="r")
    titles=load(tokens/"title_words.npy"); queries=load(tokens/"query_words.npy")
    vocab=int((tokens/"vocab_size").read_text())
    names=json.loads((base/"names.json").read_text())
    col=np.array([names.index(name) for name in BASE_COLUMNS],dtype="int32")
    for split in ("train","test"):
        x=load(base/f"X_{split}.npy"); g=load(base/f"g_{split}.npy")
        ti=load(tokens/f"{split}_title.npy");qi=load(tokens/f"{split}_query.npy")
        assert x.shape[0]==len(g)==len(ti)==len(qi)
        path=dest/f"history_context_{split}.npy"
        tmp=path.with_suffix(".partial")
        o=np.lib.format.open_memmap(tmp,mode="w+",shape=(len(g),len(NAMES)),dtype=np.float32)
        lib.build_context(len(g),x.shape[1],titles.shape[1],queries.shape[1],vocab,len(NAMES),g,ti,qi,titles,queries,col,x,o)
        o.flush()
        del o
        tmp.replace(path)
        print(split,x.shape[0],flush=True)
    (dest/"history_context_names.json").write_text(json.dumps(NAMES))
if __name__=="__main__":
    main()
