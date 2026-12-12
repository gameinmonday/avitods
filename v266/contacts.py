"""Use the three calibrated V6 models at their own chronological cutoff."""
import numpy as np

from v6 import tiny
from v237.diagnose import forecasts
from v241.rescore import inputs
from v259.archive import npy_hash
from v259.measure import display
from v266.plan import ROOT, V6_SEEDS, sha


def paths(h, gap):
    if h == 1:
        return [gap / f"gap_networks/{k}.pt" for k in V6_SEEDS]
    assert h in (2, 3)
    name, stage = ("early", "day2") if h == 2 else ("valid", "late")
    return [ROOT / f"v6/tiny/tiny_{name}.pt",
            *[ROOT / f"results_v67/bag/seed{s}/{stage}.pt" for s in V6_SEEDS[1:]]]


def score(b, h, gap, audit):
    day = int(b.d.name)
    assert day > h or day == h == 2
    data = inputs(b)
    history = np.load(ROOT / "cache/day_train.npy", mmap_mode="r") < h
    groups = np.load(ROOT / "cache/g_train.npy", mmap_mode="r")
    count = int(history.sum())
    starts = np.r_[0, 1 + np.flatnonzero(groups[1:] != groups[:-1])]
    n_groups = int(history[starts].sum())
    values, sources = [], []
    for seed, path in zip(V6_SEEDS, paths(h, gap), strict=True):
        model, spec = tiny.load_checkpoint(path)
        details = spec["diagnostics"]
        assert details["seed"] == seed == spec["settings"]["seed"]
        assert details["cal_day"] == h-1
        assert details["fit_rows"] + details["cal_rows"] == count
        assert details["fit_queries"] + details["cal_queries"] == n_groups
        sources.append(sha(path))
        values.append(tiny.predict_proba(model, spec, data))
    pred = np.stack(values)
    reference = None
    if (h, day) == (1, 4):
        np.testing.assert_array_equal(b.d.rows, np.load(gap / "provenance/test_rows.npy"))
        reference = np.stack([np.load(gap / f"gap_networks/{s}.npy") for s in V6_SEEDS])
    if (h, day) in ((2, 2), (3, 4)):
        reference = forecasts(b)
    err = None
    if reference is not None:
        np.testing.assert_allclose(pred, reference, rtol=2e-5, atol=2e-7)
        err = float(np.abs(pred - reference).max())
    audit[f"{h}_{day}"] = dict(fit=h, day=day, inputs=count, queries=n_groups, weights=sources,
                               sha256=npy_hash(pred), max_error_against_archive=err)
    print("V6", h, day, "archived max difference", err, flush=True)
    return pred


def check_two_days(gap, audit):
    # D2 is the existing prediction window of the D0-1 models. No D2 outcome is read here.
    b, _ = display(2)
    score(b, 2, gap, audit)
