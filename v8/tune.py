"""Prespecified small changes to the V3 ensemble. Search days 0–2, then compare three recipes on day 3."""
import argparse
import copy
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, paired_delta
from v8.data import BASE, Split, load_split

OUT = ROOT / "results_v8"
BASELINE = {"hard16_share": 0.20, "operation": {"kind": "none"}}
FAMILIES = ("hard16", "components", "combined")
TOL = 1e-14


def coefficients(split, recipe):
    """Apply a nominal edit to the stored coefficients of each query fold."""
    weights = split.v2_weights.copy()
    operation = recipe["operation"]
    kind = operation["kind"]
    if kind == "multiply":
        weights[:, BASE.index(operation["model"])] *= operation["factor"]
        weights /= weights.sum(axis=1, keepdims=True)
    elif kind == "transfer":
        weights[:, BASE.index(operation["source"])] -= operation["amount"]
        weights[:, BASE.index(operation["dest"])] += operation["amount"]
    elif kind != "none":
        raise ValueError(f"Unrecognized weight operation {kind}")
    if np.min(weights) < 0 or not np.allclose(weights.sum(axis=1), 1.0, atol=1e-12):
        raise ValueError("An edit has produced invalid convex combination weights")
    share = np.clip(split.share + round(recipe["hard16_share"] - 0.20, 12), 0.0, 1.0)
    return weights, share


def predict(split, recipe):
    """Full scores in original split row order. Accept a split ID/name or a preloaded Split."""
    d = split if isinstance(split, Split) else load_split(split)
    weights, share = coefficients(d, recipe)
    return d.reconstruct(weights, share)[1]


def grid():
    hard = [{"hard16_share": v, "operation": {"kind": "none"}}
            for v in (.10, .15, .20, .25, .30, .35, .40)]
    operations = [{"kind": "none"}]
    for name in BASE:
        for factor in (.8, .9, 1.1, 1.2):
            operations.append({"kind": "multiply", "model": name, "factor": factor})
    for source in BASE:
        for dest in BASE:
            if source != dest:
                for amount in (.02, .04):
                    operations.append({"kind": "transfer", "source": source, "dest": dest, "amount": amount})
    return {"hard16": hard, "components": [{"hard16_share": .20, "operation": op} for op in operations]}


def key(recipe):
    return json.dumps(recipe, sort_keys=True, separators=(",", ":"))


def eligible(d):
    """Removing entire zero-IDCG queries preserves both per-query standardizations exactly."""
    full = PreparedNDCG(d.group, d.item, d.y)
    take = np.repeat(full.ideal > 0, full.sizes)
    fields = ("rows", "group", "item", "y", "fold", "config", "raw", "z", "baseline", "incumbent")
    reduced = replace(d, **{name: getattr(d, name)[take] for name in fields})
    metric = PreparedNDCG(reduced.group, reduced.item, reduced.y)
    return reduced, metric


def write_json(name, data):
    OUT.mkdir(exist_ok=True)
    path = OUT / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def read_json(name):
    return json.loads((OUT / name).read_text())


def score_day(day, recipes, result):
    d, metric = eligible(load_split(day, labels=True))
    ref = metric.per_query(d.incumbent)
    n = len(ref)
    for recipe in recipes:
        k = key(recipe)
        if str(day) in result.get(k, {}).get("days", {}):
            continue
        scores = predict(d, recipe)
        if recipe == BASELINE:
            np.testing.assert_array_equal(scores, d.incumbent)
        values = metric.per_query(scores)
        w, h = coefficients(d, recipe)
        movement = float(np.abs(w - d.v2_weights).sum() + np.abs(h - d.share).sum())
        row = result.setdefault(k, dict(recipe=recipe, movement=movement,
                                        weights=dict(zip(BASE, w[0].tolist())), days={}))
        row["days"][str(day)] = dict(ndcg=float(values.mean()), **paired_delta(values, ref))
        if day == 0:
            folds = d.fold[metric.starts]
            row["day0_folds"] = {
                str(f): dict(ndcg=float(values[folds == f].mean()), **paired_delta(values[folds == f], ref[folds == f]))
                for f in np.unique(folds)}
    print(f"Finished {day=} ({n} eligible queries; {len(recipes)} recipes)", flush=True)


def summarize(row, days):
    data = [row["days"][str(day)] for day in days]
    n = sum(p["n"] for p in data)
    return dict(n=n, ndcg=sum(p["ndcg"] * p["n"] for p in data) / n,
                delta=sum(p["mean"] * p["n"] for p in data) / n,
                positive_days=sum(p["mean"] > TOL for p in data))


def choose(recipes, trials, days):
    required = int(np.ceil(2 * len(days) / 3))
    best_recipe, best_delta, best_move = BASELINE, 0.0, 0.0
    for recipe in recipes:
        row = trials[key(recipe)]
        summary = summarize(row, days)
        delta, movement = summary["delta"], row["movement"]
        if delta <= TOL or summary["positive_days"] < required:
            continue
        if delta > best_delta + TOL or (abs(delta - best_delta) <= TOL and movement < best_move - TOL):
            best_recipe, best_delta, best_move = recipe, delta, movement
    return best_recipe


def combine(hard, components):
    return {"hard16_share": hard["hard16_share"], "operation": copy.deepcopy(components["operation"])}


def unique(recipes):
    return list({key(r): r for r in recipes}.values())


def early():
    families = grid()
    recipes = unique(families["hard16"] + families["components"])
    trials = {}
    days = [0, 1, 2]
    for day in days:
        score_day(day, recipes, trials)
    best = {family: choose(variants, trials, days) for family, variants in families.items()}
    combo = combine(best["hard16"], best["components"])
    # These auxiliary leave-one-day-out choices describe robustness. They never enter D3 selection.
    cv = {}
    for hold in days:
        train = [day for day in days if day != hold]
        fits = {family: choose(variants, trials, train) for family, variants in families.items()}
        cv[hold] = dict(train=train, fits=fits, combination=combine(fits["hard16"], fits["components"]))
    extra = unique([combo] + [v["combination"] for v in cv.values()])
    for day in days:
        score_day(day, extra, trials)
    best["combined"] = choose([BASELINE, combo], trials, days)
    for hold, desc in cv.items():
        desc["fits"]["combined"] = choose([BASELINE, desc["combination"]], trials, desc["train"])
        desc["held_out"] = {name: trials[key(r)]["days"][str(hold)] for name, r in desc["fits"].items()}
    for row in trials.values():
        row["pooled"] = summarize(row, days)
    early_winners = {name: trials[key(recipe)] for name, recipe in best.items()}
    early_report = dict(selection_days=days, families=list(FAMILIES), finalists=early_winners,
                        leave_one_day_out=cv, combined_proposal=combo)
    by_family = {name: [key(r) for r in candidates] for name, candidates in families.items()}
    by_family["combined"] = [key(BASELINE), key(combo)]
    write_json("early_trials.json", dict(primary_grid=by_family, trials=list(trials.values())))
    write_json("early_choice.json", early_report)
    for name, row in early_winners.items():
        print(name, row["recipe"], row["pooled"], flush=True)


def day3():
    early_report = read_json("early_choice.json")
    d = load_split(3, labels=True)
    metric = PreparedNDCG(d.group, d.item, d.y)
    observed = metric.ideal > 0
    ref = metric.per_query(d.incumbent)[observed]
    fold = d.fold[metric.starts][observed]
    np.testing.assert_array_equal(predict(d, BASELINE), d.incumbent)
    records = {}
    for family in FAMILIES:
        early_row = early_report["finalists"][family]
        recipe = early_row["recipe"]
        values = metric.per_query(predict(d, recipe))[observed]
        folds = {str(f): dict(ndcg=float(values[fold == f].mean()), **paired_delta(values[fold == f], ref[fold == f]))
                 for f in np.unique(fold)}
        assert len(folds) == 5
        win = sum(f["mean"] > TOL for f in folds.values())
        paired = paired_delta(values, ref)
        passed = paired["mean"] > TOL and win >= 3 and early_row["pooled"]["delta"] > TOL
        w, h = coefficients(d, recipe)
        records[family] = dict(recipe=recipe, movement=early_row["movement"], early=early_row["pooled"],
                               ndcg=float(values.mean()), paired=paired, folds=folds, fold_wins=win,
                               passed=passed, fold_weights=dict(zip(range(len(h)), w.tolist())),
                               fold_hard16_shares=h.tolist())
    passing = [f for f in FAMILIES if records[f]["passed"]]
    pool = passing or list(FAMILIES)
    def selection_value(f):
        r = records[f]
        return r["paired"]["mean"] if passing else r["early"]["delta"]
    highest = max(map(selection_value, pool))
    tied = [f for f in pool if abs(selection_value(f)-highest) <= TOL]
    family = min(tied, key=lambda f: records[f]["movement"])
    result = dict(selected_family=family, recipe=records[family]["recipe"], diagnostic_only=not bool(passing),
                  confirmatory_pass=bool(passing), early_days=[0, 1, 2], confirmation_day=3,
                  baseline_day3=float(ref.mean()), finalists=records,
                  selection_rule="Positive pooled D0–2, positive D3 and at least three winning D3 folds. "
                                 "Maximize D3 gain, then minimize nominal L1 weight movement plus hard16 share movement. "
                                 "If no passing proposal, return best early proposal as diagnostic only.")
    write_json("choice.json", result)
    print(json.dumps({k: result[k] for k in ("selected_family", "recipe", "confirmatory_pass")}), flush=True)
    for f, r in records.items():
        print(f, r["paired"], r["fold_wins"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("early", "day3"))
    args = cli.parse_args()
    {"early": early, "day3": day3}[args.stage]()
