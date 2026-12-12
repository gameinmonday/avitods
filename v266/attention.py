"""Reproduce the three augmented networks at the exact V259 training cutoffs."""
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from v203 import data as source
from v253 import fit as a
from v259.archive import npy_hash
from v266.plan import ROOT, PAIRS, SEEDS, sha, read, save, freeze


def readonly(part):
    """Block feature builds and verify the arrays instead."""
    assert part == "train"
    local = read(source.FOLDER / "train.json")
    assert local["source"] == sha(ROOT / "v203/data.py")
    assert local["sha"] == sha(source.TEMP / "local_train.npy")
    record = read(source.TEMP / "train.json")
    assert record["input"]["source"] == sha(ROOT / "v190/tokens.py")
    for field in ("query", "title"):
        assert sha(source.TEMP / f"train_{field}.npy") == record[field]


def blocks():
    # Only h=2 requires a refit. Discard all actions outside D0-1 before the
    # trainer or the positive-display sampler has access to the data.
    original = source.raw
    def fields(name, part, *args):
        x = original(name, part, *args)
        if name != "y":
            return x
        today = original("day", part)
        keep = today < 2
        y = np.zeros_like(x, subok=False)
        y[keep] = x[keep]
        return y
    with patch.object(source, "prepare", readonly), patch.object(source, "raw", fields):
        data = a.Calibrated("train")
    assert not data.positive[data.day >= 2].any()
    np.testing.assert_array_equal(np.repeat(data.day, data.sizes), original("day", "train"))
    return data


def retrain(data, seed, key, initial, work):
    """Capture h=2 in memory, following v254.rescore, in a private temporary directory."""
    reference = a.fit.predict
    kept = []
    def capture(d, idx, net):
        assert np.all(d.day[idx] == 2)
        if not kept:
            kept.append(net)
        return reference(d, idx, net)
    with TemporaryDirectory(dir=work) as directory:
        temp = Path(directory)
        with patch.object(a, "CACHE", temp), patch.object(a, "OUT", temp), \
                patch.object(a.fit, "predict", capture):
            a.run(data, "augment", seed, "h2")
        # Training statistics and both D2 output columns must reproduce exactly.
        assert read(temp / f"{key}.json") == initial
        for filename, digest in initial["hashes"].items():
            assert sha(temp / filename) == sha(a.CACHE / filename) == digest
    return kept[0].eval()


def weights(data, seed, h, key, initial, work):
    if h == 2:
        return retrain(data, seed, key, initial, work)
    assert h in (1, 3)
    path = a.CACHE / f"{key}.pt"
    replay = read(ROOT / f"results_v254/rescore/{key}.json")
    assert replay["code"] == sha(ROOT / "v254/rescore.py")
    assert replay["weights"] == sha(path) and replay["forecasts"] == initial["hashes"]
    net = a.fit.Compass(data.x.shape[1], "edge")
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return net.eval()


def predict(data, model, day):
    selected = data.rows[data.day == day]
    keep = np.repeat(data.day == day, data.sizes)
    outputs = []
    # No label fields exposed to either forward pass.
    with patch.object(data, "y", None), patch.object(data, "positive", None):
        for rate in (1., 0.):
            data.rate = rate
            result = a.fit.predict(data, selected, model)
            outputs.append(result[keep, 0])
            del result
    x = np.column_stack(outputs)
    assert np.isfinite(x).all()
    return x


def main(directory):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    frozen = freeze()
    assert tuple(a.SEEDS) == SEEDS
    data = blocks()
    records = {}
    for h in (2, 1, 3):
        for seed in SEEDS:
            key = f"augment_{seed}_h{h}"
            initial = read(a.OUT / f"{key}.json")
            for path, digest in initial["params"]["source"].items():
                assert sha(ROOT / path) == digest
            assert initial["params"]["seed"] == seed and initial["params"]["mode"] == "augment"
            assert initial["training"]["params"]["until"] == h
            net = weights(data, seed, h, key, initial, directory)
            tensor_hash = sha256()
            for name, value in net.state_dict().items():
                tensor_hash.update(name.encode())
                tensor_hash.update(value.detach().cpu().contiguous().numpy().tobytes())
            info = dict(seed=seed, fit=h, state_sha256=tensor_hash.hexdigest(), forecasts={},
                        verification=initial["hashes"], refit=h == 2)
            for train, day in PAIRS:
                if h != train:
                    continue
                assert day > h
                logits = predict(data, net, day)
                digest = npy_hash(logits)
                if day == 4 and h != 2:
                    assert initial["hashes"][f"{key}_4.npy"] == digest
                name = f"mean_{seed}_{h}_{day}.npy"
                np.save(directory / name, logits.astype(float).mean(1))
                info["forecasts"][str(day)] = dict(rows=len(logits), logits_sha256=digest,
                                                   mean_sha256=sha(directory / name))
            records[key] = info
            print("Checked", key, sorted(info["forecasts"]), flush=True)
            del net
    assert freeze() == frozen
    save(directory / "attention.json", records)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
