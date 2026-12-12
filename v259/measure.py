"""Transfer without tuning. Only the evaluation step can read the action labels."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from evaluate import PreparedNDCG, group_starts
from v27.uncertainty import ci
from v224 import measure as prior
from v240.build import raw
from v240.rules import order
from v259.archive import ROOT, SPLITS


MODELS = ("memory", "demand", "solo", "combined")
PAIRS = (("demand", "memory"), ("combined", "demand"),
         ("combined", "memory"), ("solo", "memory"), ("combined", "solo"))


def display(day):
    rows = np.flatnonzero(raw("day") == day)
    group, item = raw("g")[rows], raw("item")[rows]
    starts = group_starts(group)
    sizes = np.diff(np.r_[starts, len(rows)])
    np.testing.assert_array_equal(item, np.arange(len(item)) - np.repeat(starts, sizes))
    data = SimpleNamespace(group=group, item=item, name=str(day), rows=rows)
    return SimpleNamespace(starts=starts, sizes=sizes, d=data), raw("X")[rows]


def sort(b, scores):
    assert scores.shape == b.d.item.shape and np.isfinite(scores).all()
    return np.lexsort((b.d.item, -scores, b.d.group))


def forecast(h, day, demand, penalty):
    b, features = display(day)
    assert len(demand) == len(penalty) == len(features)
    seed_scores = np.stack([prior.score(seed, h, day) for seed in prior.SEEDS]).astype(float)
    assert seed_scores.shape == (7, len(features))
    base = prior.predict(b, prior.scores(b, features, h, day), prior.graph(h, day),
                         seed_scores, features)
    s = base["memory"]
    ranks = order(b, s, {"demand": demand})["demand"]
    promoted = prior.ordered(b, s, ranks)
    # Verify each transition from the old sorted scores and the intended adjacent order.
    before, after = sort(b, s), sort(b, promoted)
    fixed = (b.d.item == 0) | (b.d.item >= 10)
    np.testing.assert_array_equal(after[fixed], before[fixed])
    values, actual = s[before].copy(), promoted[after]
    tied = (values[1:] >= actual[:-1]) & (b.d.item[1:] != 0)
    values[1:] = np.where(tied, np.nextafter(actual[:-1], -np.inf), values[1:])
    np.testing.assert_array_equal(actual, values)
    adjusted = (s + demand)[after]
    adjacent = (b.d.item[1:] >= 2) & (b.d.item[1:] < 10)
    assert np.all(adjusted[:-1][adjacent] >= adjusted[1:][adjacent])
    ties = adjacent & (adjusted[:-1] == adjusted[1:])
    assert np.all(after[:-1][ties] < after[1:][ties])
    base.update(demand=promoted, solo=s+penalty, combined=promoted+penalty)
    return b, base, features[b.starts, 3].astype(int)


def evaluate(b, predictions, categories, meta, expected):
    """Score only after all four variants have been computed for every display."""
    labels = raw("y")[b.d.rows]
    metric = PreparedNDCG(b.d.group, b.d.item, labels)
    weights = np.where(b.d.item < 10, 1. / np.log2(2. + b.d.item.astype(float)), 0.)

    def total(v):
        return np.add.reduceat(v, b.starts)

    ideal = total(labels[sort(b, labels.astype(float))] * weights)
    np.testing.assert_allclose(ideal, metric.ideal, atol=6e-15, rtol=0)
    ok = ideal > 0
    assert ok.sum() == expected.n
    table = meta.loc[metric.group_ids[ok], ["day", "component", "pooled_odds"]].copy()
    assert table.index.is_unique and table.day.eq(int(b.d.name)).all()
    table["category"] = categories[ok]
    for key in prior.NAMES:
        assert abs(metric.mean(predictions[key]) - float(expected[key])) < 2e-14, key
    table["v3"] = metric.per_query(predictions["v3"])[ok]
    ranks = {}
    for key in MODELS:
        scores = predictions[key]
        indices = sort(b, scores)
        ranks[key] = rank = np.empty(len(scores), dtype=np.int32)
        rank[indices] = b.d.item
        ordered_y = labels[indices]
        total_gain = total(weights * ordered_y)[ok] / ideal[ok]
        np.testing.assert_allclose(total_gain, metric.per_query(scores)[ok], atol=2e-15, rtol=0)
        table[key] = total_gain
        for target, label in ((1, "open"), (3, "contact")):
            mask = ordered_y == target
            table[f"{key}_{label}"] = total(weights * target * mask)[ok] / ideal[ok]
            table[f"{key}_{label}_slots"] = total((mask & (weights > 0)).astype(int))[ok]
        np.testing.assert_allclose(table[key+"_open"] + table[key+"_contact"], total_gain,
                                   atol=2e-15, rtol=0)
    for key, ref in PAIRS:
        new, old = ranks[key], ranks[ref]
        moving = (new != old) & (np.minimum(new, old) < 10)
        prefix = key+"_"+ref+"_"
        table[prefix+"changed"] = np.logical_or.reduceat(moving, b.starts)[ok]
        table[prefix+"leader"] = np.logical_or.reduceat(moving & (new == 0), b.starts)[ok]
        table[prefix+"membership"] = np.logical_or.reduceat((old < 10) != (new < 10), b.starts)[ok]
        for direction, cond in (("up", new < old), ("down", new > old)):
            table[prefix+direction] = total((moving & (labels == 3) & cond).astype(int))[ok]
    for field in ("leader", "membership"):
        assert not table["demand_memory_"+field].any()
    return table


def paired(f, groups, key, ref):
    delta = (f[key] - f[ref]).to_numpy()
    info = ci(delta, np.ones(len(f)), groups)
    weighted = np.average(delta, weights=f.pooled_odds.clip(.2, 5.))
    row = dict(model=key, reference=ref, delta=info["mean"], clusters=info["clusters"],
               low95=info["ci95"][0], high95=info["ci95"][1], weighted=weighted,
               wins=int((delta > 1e-14).sum()), losses=int((delta < -1e-14).sum()))
    for label in ("open", "contact"):
        v = (f[f"{key}_{label}"] - f[f"{ref}_{label}"]).to_numpy()
        row[label+"_delta"] = v.mean()
        row[label+"_slots"] = (f[f"{key}_{label}_slots"] - f[f"{ref}_{label}_slots"]).sum()
        if label == "contact":
            row["contact_low95"], row["contact_high95"] = ci(v, np.ones(len(f)), groups)["ci95"]
    assert abs(row["delta"] - row["open_delta"] - row["contact_delta"]) < 1e-14
    for field in ("changed", "leader", "membership", "up", "down"):
        row[field] = f[f"{key}_{ref}_{field}"].sum()
    sorted_d = np.sort(delta)
    row["omit_best"] = sorted_d[:-1].mean()
    row["omit_five"] = sorted_d[:-5].mean()
    by_cat = (f[key] - f[ref]).groupby(f.category).agg(["sum", "size"])
    row["omit_category_min"] = ((delta.sum() - by_cat["sum"])/(len(f) - by_cat["size"])).min()
    return row


def run(demand, penalty):
    assert tuple(prior.COMBOS) == SPLITS
    summary = pd.read_csv(ROOT / "results_v224/checks/summary.csv", float_precision="round_trip")
    meta = prior.original().set_index("query_index")
    samples, totals, contrasts = {}, [], []
    for h, day in SPLITS:
        b, forecasts, cats = forecast(h, day, demand[h, day], penalty[day])
        target = summary.loc[(summary.fit == str(h)) & (summary.day == str(day))]
        assert len(target) == 1
        samples[h, day] = evaluate(b, forecasts, cats, meta, target.iloc[0])
        del b, forecasts, cats
        print("Verified V224 and independent NDCG", h, day, flush=True)

    def record(h, day, skipped, f):
        assert f.index.is_unique
        context = dict(fit=h, day=day, skipped=skipped, n=len(f))
        groups = pd.MultiIndex.from_frame(f[["day", "component"]])
        interaction = f.combined - f.demand - f.solo + f.memory
        bounds = ci(interaction.to_numpy(), np.ones(len(f)), groups)["ci95"]
        totals.append(dict(**context, **{k: f[k].mean() for k in ("v3", *MODELS)},
                           interaction=interaction.mean(), interaction_low95=bounds[0],
                           interaction_high95=bounds[1]))
        for model, ref in PAIRS:
            contrasts.append(dict(**context, **paired(f, groups, model, ref)))

    for (h, day), f in samples.items():
        record(h, day, day-h, f)
    for skipped in (1, 2):
        # A day belongs to one pair at a given gap. Pooling all six reuses evaluation rows.
        parts = [v for (h, d), v in samples.items() if d-h == skipped]
        record("rolling", "pooled", skipped, pd.concat(parts, verify_integrity=True))
    return pd.DataFrame(totals), pd.DataFrame(contrasts)
