"""Replay V254, V258 and V263, cross-checking the release and research implementations."""
import numpy as np
import pandas as pd

from evaluate import PreparedNDCG
from v180.context import ordered
from v203.check import zscore
from v222.guard import vote
from v233.base import read as memory
from v240.build import raw
from v250.base import CACHE as FULL
from v258.predict import review
from v258.rule import predictions
from v263.decision import independent
from v263.stack import net, combine
from v266.plan import SEEDS, ROOT, NAMES, read, sha


def attention(b, directory, records, h, day):
    values = []
    for seed in SEEDS:
        meta = records[f"augment_{seed}_h{h}"]["forecasts"][str(day)]
        file = directory / f"mean_{seed}_{h}_{day}.npy"
        assert meta["mean_sha256"] == sha(file)
        x = np.load(file)
        assert len(x) == meta["rows"] == len(b.d.rows)
        values.append(.04 * zscore(b, x))
    signals = np.stack(values)
    if (h, day) in ((1, 4), (3, 4)):
        np.testing.assert_array_equal(signals, net(b, None, day, h))
    return signals


def apply(b, base, demand, penalty, prob, signals):
    proposed, matched, state = predictions(b, base["memory"], demand, penalty, prob,
                                           ordered, verify=True)
    np.testing.assert_array_equal(matched, base["combined"])
    entry = proposed["review"]
    np.testing.assert_array_equal(entry, review(b, base["memory"], demand, penalty, prob))
    controls = combine(b, matched, entry, signals, prob)
    result = dict(combined=matched, random=vote(b, matched, signals, 2), review=entry,
                  joint=controls["joint"], allow=controls["allow"])
    assert tuple(result) == NAMES
    np.testing.assert_array_equal(result["allow"], independent(b, entry, signals, prob))
    # The veto operates on a whole display, never on a subset of its proposed exchanges.
    moved = np.logical_or.reduceat(result["joint"] != entry, b.starts)
    accepted = np.logical_or.reduceat(result["allow"] != entry, b.starts)
    np.testing.assert_array_equal(result["allow"],
                                  np.where(np.repeat(accepted, b.sizes), result["joint"], entry))
    log = dict(n=len(b.starts), reviews=int((state.votes < 2).sum()),
               proposed=int(moved.sum()), accepted=int(accepted.sum()))
    return result, log


def overlap(b, h, demand, penalty, prob, signals):
    """Audit the common D4 controls on the original full base, independently of V259."""
    assert h in (1, 3) and b.d.name == "4"
    key = "gap" if h == 1 else "4"
    full = FULL / (key + ".npy")
    assert sha(full) == read(ROOT / "results_v250/baseline/files.json")[key]["vector"]
    base = dict(memory=memory(key), combined=np.load(full))
    out, _ = apply(b, base, demand, penalty, prob, signals)
    metric = PreparedNDCG(b.d.group, b.d.item, raw("y")[b.d.rows])
    ok = metric.ideal > 0
    filename = "gap_query.csv.gz" if h == 1 else "per_query.csv.gz"
    for folder, methods in (("248/stack", ["combined"]), ("254/stability", ["random"]),
                            ("258/entry", ["review"]), ("263/stack", ["joint", "allow"])):
        path = ROOT / f"results_v{folder}" / filename
        table = pd.read_csv(path, float_precision="round_trip").set_index("query_index")
        for name in methods:
            column = "penalty" if name == "combined" else name
            actual = metric.per_query(out[name])[ok]
            expected = table.loc[metric.group_ids[ok], column].to_numpy()
            np.testing.assert_allclose(actual, expected, atol=2e-15, rtol=0.)
    print("Full controls verified at h", h, flush=True)
    return int(ok.sum())
