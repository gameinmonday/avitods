"""Reproduce the item-disjoint category-only baseline on training days 0–2."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from v5.market.market import keys, read

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
def main():
    cache = ROOT / "cache"
    idx = np.flatnonzero(read(cache, "day_train") < 3)
    item_fold = keys(ROOT, "train", idx) & 1
    features = read(cache, "X_train")
    names = json.loads((cache / "names.json").read_text())
    category = features[idx, names.index("category")].astype("int32")
    y = np.log1p(features[idx, names.index("price")].clip(min=0))
    predicted = np.empty(len(idx), dtype="float32")
    for fold in (0, 1):
        fit = item_fold != fold
        # Shrink the fold-specific category mean to its global mean with 5 observations.
        total = np.bincount(category[fit], weights=y[fit], minlength=1024)
        count = np.bincount(category[fit], minlength=1024)
        mean = (total + 5 * float(y[fit].mean())) / (count + 5)
        predicted[~fit] = mean[category[~fit]]
    result = {
        "source": "train.csv.gz days 0–2",
        "split": "Two folds based on the item_id hash. All occurrences of a held-out item are excluded from fitting.",
        "rows": len(idx),
        "log1p_price_mae": float(abs(y - predicted).mean()),
        "log1p_price_r2": float(1 - np.mean((y - predicted) ** 2) / np.var(y)),
        "reproduce": "OPENBLAS_NUM_THREADS=1 python v5/market/category_benchmark.py",
    }
    (HERE / "category_benchmark.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
