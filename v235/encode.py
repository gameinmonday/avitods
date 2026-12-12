"""Cache numerical device descriptors only. No strings or labels are persisted."""
import argparse
from pathlib import Path
import pandas as pd
from v235.parse import CATEGORIES, TYPES, parse, checks, np
from v223.measures import measure
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_v235/roles"


def extract(part, categories, active):
    checks()
    data = np.zeros((len(categories), 2), dtype=TYPES)
    enabled = active & np.isin(categories, CATEGORIES)
    start = 0
    for frame in pd.read_csv(ROOT/f"data/{part}.csv.gz", usecols=["query", "title", "category"],
                             keep_default_na=False, dtype={"query":str, "title":str}, chunksize=50000):
        stop = start + len(frame)
        np.testing.assert_array_equal(categories[start:stop], frame.category)
        ix = np.flatnonzero(enabled[start:stop])
        if len(ix):
            cat = categories[start+ix].astype(int).tolist()
            for j, column in enumerate(["query", "title"]):
                pairs = zip(frame[column].to_numpy()[ix], cat)
                data[start+ix, j] = np.fromiter((parse(s, c) for s, c in pairs), dtype=TYPES, count=len(ix))
        start = stop
    assert start == len(categories)
    parse.cache_clear()
    measure.cache_clear()
    return data


def prepare(days):
    OUT.mkdir(exist_ok=True, parents=True)
    split = np.load(ROOT / "cache/day_train.npy", mmap_mode="r")
    category = np.load(ROOT / "cache/X_train.npy", mmap_mode="r")[:, 3].astype(int)
    data = extract("train", category, np.isin(split, days))
    for day in days:
        z = data[split == day]
        old = np.load(ROOT/f"results_v223/measures/day{day}.npz")["parts"]
        mask = np.isin(category[split == day], CATEGORIES)
        qty = old["value"][:, 1]
        ok = (old["kind"][:, 1] == 1) & ((old["flags"][:, 1] & 32) == 0)
        np.testing.assert_array_equal(z[:, 1]["prior"], np.where(ok & mask, qty, 0.))
        np.testing.assert_array_equal(z[:, 0]["known"], (old["kind"][:, 0] > 0) & mask)
        np.savez_compressed(OUT / f"day{day}.npz", rows=z)
        print(day, len(z), "old and new", np.count_nonzero(z[:,1]["prior"]),
              np.count_nonzero(z[:,1]["gb"]), flush=True)


def read(b):
    with np.load(OUT / f"day{b.d.name}.npz") as f:
        rows = f["rows"]
    assert rows.shape == (len(b.d.group), 2)
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("period", choices=["early", "late"])
    prepare([0,1,2] if cli.parse_args().period == "early" else [3,4])
