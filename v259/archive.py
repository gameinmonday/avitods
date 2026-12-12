"""Rebuild two frozen, label-free price corrections for V224's date pairs."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from v235.predict import offsets
from v240 import build
from v240.rules import changes


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_v259"
SPLITS = ((1, 2), (1, 3), (2, 3), (2, 4), (3, 4), (1, 4))
REFERENCES = {(3, 4): "4", (1, 4): "gap"}


def receipt(path):
    return json.loads((ROOT / path).read_text())


def validate_files(files):
    for path, digest in files.items():
        if build.sha(ROOT / path) != digest:
            raise RuntimeError(f"Different source or input: {path}")


def npy_hash(x):
    out = BytesIO()
    np.save(out, x, allow_pickle=False)
    return sha256(out.getbuffer()).hexdigest()


def verify_inputs():
    """Use the archived release sources and local caches without repairing any cache."""
    for v in (240, 248):
        validate_files(receipt(f"results_v{v}/decision/choice.json")["source"])
    validate_files(receipt("results_v235/audit/train.json")["code"])
    meta = receipt("results_v197/.scratch/train.json")
    validate_files(meta["inputs"])
    validate_files({"results_v197/.scratch/train.npy": meta["sha"]})
    for h, day in SPLITS:
        assert day > h > 0
        if (h, day) == (1, 4):
            continue
        record = receipt(f"results_v213/refits/d{h}_to_{day}.json")
        assert record["day"] == day and record["train_days"] == list(range(h))
        assert record["embargo"] == list(range(h, day))


def penalties():
    """Apply the independent production comparison to V235's audited descriptors."""
    info = receipt("results_v235/audit/train.json")
    days, groups = build.raw("day"), build.raw("g")
    prices = build.raw("X")[:, 1].copy()
    assert len(prices) == info["rows"] and set(np.unique(days)) == set(range(5))
    result = np.empty(len(days), dtype="<f8")
    for day in range(5):
        rows = np.flatnonzero(days == day)
        with np.load(ROOT / f"results_v235/roles/day{day}.npz") as f:
            fields = f["rows"]
        assert fields.shape == (len(rows), 2)
        args = SimpleNamespace(group=groups[rows], rows=fields, price=prices[rows])
        result[rows] = offsets(args)["penalty"]
        assert (result[rows] < 0).sum() == info["days"][str(day)]["penalty"]["minus"]
    digest = sha256(result.tobytes()).hexdigest()
    assert digest == info["f8_sha256"]["penalty"]
    assert np.isin(result, [-.10, 0.]).all()
    print("V235 penalty hash verified on", len(result), "rows", flush=True)
    return {d: result[days == d] for d in (2, 3, 4)}, digest


def archive():
    """Build a separate index for each cutoff, passing only eligible rows to C++."""
    verify_inputs()
    sources, paths = build.check_inputs("train")
    assert sources == receipt("results_v240/peers/4.json")["train"]
    with TemporaryDirectory(dir=OUT) as tmp, patch.object(build, "TEMP", Path(tmp)):
        engine = build.compile_engine()
    data = build.assemble("train", engine, paths)
    days = build.raw("day")
    np.testing.assert_array_equal(data["day"], days)
    views = build.raw("X")[:, 8].copy()
    demand, logs = {}, []
    for h in (1, 2, 3):
        assert build.SCHEDULE[str(h)] == h
        train = data[days < h]
        assert set(np.unique(train["day"])) == set(range(h))
        n_indexed = set()
        for day in sorted(d for k, d in SPLITS if k == h):
            heldout = days == day
            target = data[heldout]
            assert train["day"].max() + 1 < target["day"].min() == day
            features, counts = build.generate(engine, train, target, str(h))
            assert len(counts) == 1
            n_indexed.add(counts[0])
            digest = npy_hash(features)
            match = REFERENCES.get((h, day))
            if match:
                old = receipt(f"results_v240/peers/{match}.json")
                assert old["sha"] == digest and old["reference_listings"] == counts
                assert old["training_dates"] == list(range(h))
            # Only price, views and three columns of the archive enter demand.
            a = np.zeros((len(target), 9), dtype=np.float32)
            a[:, 1], a[:, 8] = target["price"], views[heldout]
            delta = changes(a, features)["demand"]
            n, price, ctr = (features[:, build.FEATURES.index(k)]
                             for k in ("n", "value_pct", "center_pct"))
            active = (n >= 5) & (ctr >= .75) & (a[:, 1] > 0) & (a[:, 8] == 0)
            manual = np.where(price <= .25, .10, np.where(price >= .75, -.10, 0.))
            np.testing.assert_array_equal(delta, manual * active)
            demand[h, day] = delta
            logs.append(dict(fit=h, day=day, skipped=day-h, history_rows=len(train),
                             target_rows=len(target), archive_listings=counts[0],
                             five_peers=int((n >= 5).sum()), promoted=int((delta > 0).sum()),
                             demoted=int((delta < 0).sum()), features_sha256=digest, v240=match))
            print("Checked archive", h, day, len(target), counts[0], match, flush=True)
            del target, features, a, n, price, ctr
        assert len(n_indexed) == 1
        del train
    assert set(demand) == set(SPLITS)
    return demand, logs
