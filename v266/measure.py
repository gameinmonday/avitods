"""Paired changes on each held-out day and on non-overlapping rows at a fixed gap."""
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from v240.build import raw
from v259 import measure as baseline
from v266.contacts import check_two_days, score
from v266.plan import ROOT, NAMES, PAIRS, CONTRASTS, SEEDS, read
from v266.stages import attention, apply, overlap


def evaluate(b, base, extra, cats, meta, reference):
    # V224 already uses "joint" for an upstream score whose archived NDCG is checked.
    # Keep both stages distinct until the new metrics have passed those checks.
    def alias(k):
        return "joint266" if k == "joint" else k
    names = ("memory", "demand", *(alias(k) for k in NAMES))
    pairs = (("demand", "memory"), *((alias(k), alias(r)) for k, r in CONTRASTS))
    predictions = {**base, **{alias(k): v for k, v in extra.items()}}
    with patch.object(baseline, "MODELS", names), patch.object(baseline, "PAIRS", pairs):
        frame = baseline.evaluate(b, predictions, cats, meta, reference)
    frame.rename(columns=lambda c: c.replace("joint266", "joint"), inplace=True)
    y = raw("y")[b.d.rows]
    ok = np.maximum.reduceat(y, b.starts) > 0
    counts = np.add.reduceat((y == 3).astype(int), b.starts)[ok]
    np.testing.assert_array_equal(frame.index, b.d.group[b.starts][ok])
    np.testing.assert_array_equal(counts, meta.loc[frame.index, "n_contacts"])
    frame["contacts"] = counts
    return frame


def contrasts(frame, key, ref, groups):
    row = baseline.paired(frame, groups, key, ref)
    n = int(frame.contacts.sum())
    assert 0 < n and row["up"] + row["down"] <= n
    row["contacts"] = n
    row["share_up"] = row["up"] / n
    row["share_down"] = row["down"] / n
    row["share_moved"] = row["share_up"] + row["share_down"]
    row["contact_displays"] = int((frame.contacts > 0).sum())
    if (key, ref) in {("random", "combined"), ("joint", "review"),
                      ("allow", "joint"), ("allow", "review")}:
        assert row["leader"] == row["membership"] == 0
        assert row["contact_slots"] == row["open_slots"] == 0
    return row


def report(frames):
    ref = pd.read_csv(ROOT / "results_v259/summary.csv", float_precision="round_trip")
    totals, effects = [], []
    def record(h, day, skipped, frame):
        assert frame.index.is_unique
        match = ref[(ref.fit == str(h)) & (ref.day == str(day)) & (ref.skipped == skipped)]
        assert len(match) == 1 and len(frame) == match.n.iloc[0]
        for field in ("memory", "demand", "combined"):
            assert abs(frame[field].mean() - match[field].iloc[0]) <= 2e-14
        tags = dict(fit=h, day=day, skipped=skipped, n=len(frame))
        groups = pd.MultiIndex.from_frame(frame[["day", "component"]])
        totals.append(dict(**tags, **{k: frame[k].mean() for k in NAMES}))
        for k, r in CONTRASTS:
            effects.append(dict(**tags, **contrasts(frame, k, r, groups)))
    for (h, day), values in frames.items():
        record(h, day, day-h, values)
    for gap in (1, 2):
        parts = [v for (h, d), v in frames.items() if d-h == gap]
        record("rolling", "pooled", gap, pd.concat(parts, verify_integrity=True))
    return pd.DataFrame(totals), pd.DataFrame(effects)


def run(directory, gap, demand, penalty):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert tuple(baseline.SPLITS) == PAIRS
    records = read(directory / "attention.json")
    assert len(records) == 3 * len(SEEDS)
    previous = pd.read_csv(ROOT / "results_v224/checks/summary.csv", float_precision="round_trip")
    meta = baseline.prior.original().set_index("query_index")
    frames, logs, controls, v6 = {}, {}, {}, {}
    check_two_days(gap, v6)
    for h, day in PAIRS:
        code = f"{h}_{day}"
        x, y = demand[h, day], penalty[day]
        b, base, cats = baseline.forecast(h, day, x, y)
        prob = score(b, h, gap, v6)
        signals = attention(b, directory, records, h, day)
        candidates, logs[code] = apply(b, base, x, y, prob, signals)
        if (h, day) in ((1, 4), (3, 4)):
            controls[code] = overlap(b, h, x, y, prob, signals)
        target = previous[(previous.fit == str(h)) & (previous.day == str(day))]
        assert len(target) == 1
        frames[h, day] = evaluate(b, base, candidates, cats, meta, target.iloc[0])
        del b, base, cats, prob, signals, candidates
        print("Verified", h, day, "on", len(frames[h, day]), "searches", flush=True)
    summary, effects = report(frames)
    return summary, effects, dict(attention=records, contacts=v6, motion=logs, original_controls=controls)
