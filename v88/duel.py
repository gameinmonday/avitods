"""One head-to-head substitute comparison at the final V81 ranking."""
import argparse
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import lightgbm as lgb
import numpy as np
from scipy.special import expit

from evaluate import PreparedNDCG
from v72.category import baseline
from v81.window import changes
from v82.protect import ROOT, evaluate, write

OUT = ROOT / "results_v88/duel"
NAME = "substitute_duel"
SIGNED = ["log_price", "log_age", "budget_distance", "view_count", "pctr_percentile",
          "log_title_modifiers", "peer_price_distance", "peer_price_discount", "location_share"]
UNSIGNED = ["modifier_jaccard", "exact_title", "same_location", "both_priced", "same_budget",
            "v81_gap", "rank_of_upper", "rank_distance", "comparable_others", "log_query_size"]
FIELDS = SIGNED + UNSIGNED
PARAM = dict(objective="binary", num_leaves=5, max_depth=3, learning_rate=.055,
             min_data_in_leaf=110, lambda_l2=20., max_bin=31, metric="None", num_threads=1,
             deterministic=True, force_col_wise=True, verbosity=-1, seed=88023)
SPEC = dict(primary=NAME, anchor="V81 two_days", schedule={"0":[],"1":[],"2":[0],"3":[0,1],"4":[0,1,2],"test":[0,1,2,3,4]},
            feature_names=FIELDS, params=PARAM, trees=50,
            pairs="Top 13 in V81, max 3 positions apart, upper in top10, V81 gap <=0.85. "
                  "Exact title or nonempty intersection of title words absent from query with Jaccard>=.20. "
                  "Require unique V81 endpoint scores. Modifier token identity only, per V31.",
            peers="Each endpoint takes the mean log-price of other linked alternatives incident to it "
                  "in that same V81 pair graph, excluding its present opponent. No other query used.",
            training="Add both orientations of pairs where labels differ. Binary preference weighted by "
                     "absolute gain difference / full-query ideal DCG * absolute top10 discount difference. "
                     "Nonconstant, complete historical eligible queries. Fixed 0.7*V81 pair-score difference as offset.",
            inference="Antisymmetrize the tree logit correction, shrink to .35 and add the signed 0.7*V81 gap. "
                      "Only adjacent pairs with gap<=.20 and positive challenger log-odds after shrink. "
                      "Exchange at most one pair per search, maximizing the discounted excess win probability. "
                      "Position 10 can exchange with position 11. All comparisons within identical existing scores excluded.",
            gate="Positive D2, D3 with >=3/5 fold wins, D4 and weighted and unweighted late/all versus V81.")
DISC = np.r_[1. / np.log2(np.arange(2., 12.)), 0., 0., 0.]


def make_pairs(b, a, z):
    d = b.d
    part = "test" if d.name == "test" else "train"
    mods = np.load(ROOT / f"results_v31/intent/{part}_modifiers.npy", mmap_mode="r")[d.rows]
    title = np.load(ROOT / f"nn_cache/{part}_title.npy", mmap_mode="r")[d.rows]
    order = np.lexsort((d.item, -z, d.group))
    group = np.repeat(np.arange(len(b.starts)), b.sizes)
    rank = np.arange(len(order)) - np.repeat(b.starts, b.sizes)
    tie = (d.group[order[1:]] == d.group[order[:-1]]) & (z[order[1:]] == z[order[:-1]])
    tied = np.r_[tie,False] | np.r_[False,tie]
    tables = []
    for distance in (1, 2, 3):
        i = np.flatnonzero((group[distance:] == group[:-distance]) & (rank[:-distance] < 10) &
                           ~tied[:-distance] & ~tied[distance:])
        u, v = order[i], order[i + distance]
        close = z[u] - z[v] <= .85
        i, u, v = i[close], u[close], v[close]
        overlap = np.empty(len(i), dtype=np.float32)
        for start in range(0, len(i), 16384):
            sl = slice(start, start + 16384)
            l, r = mods[u[sl]], mods[v[sl]]
            hits = ((l[:,:,None] == r[:,None,:]).any(axis=2) & (l > 0)).sum(1)
            union = (l > 0).sum(1) + (r > 0).sum(1) - hits
            overlap[sl] = hits / np.maximum(1, union)
        keep = (overlap >= .20) | (title[u] == title[v])
        i = i[keep]
        tables.append((u[keep], v[keep], group[i], rank[i], np.full(len(i), distance), overlap[keep]))
    u, v, q, rank, distance, overlap = (np.concatenate(col) for col in zip(*tables))
    gap = z[u] - z[v]
    price = np.full(len(z), np.nan, np.float32)
    priced = np.isfinite(a[:,1]) & (a[:,1] > 0)
    price[priced] = np.log(a[priced,1])
    src = np.r_[u, v]
    other = np.r_[v, u]
    ok = priced[other]
    count = np.bincount(src[ok], minlength=len(z))
    total = np.bincount(src[ok], weights=price[other[ok]], minlength=len(z))

    def peer(pos, opp):
        n = count[pos] - priced[opp]
        mean = np.divide(total[pos] - np.nan_to_num(price[opp]), n, out=np.full(len(n), np.nan), where=n>0)
        return mean - price[pos], n

    pu, nu = peer(u,v)
    pv, nv = peer(v,u)
    seen = np.log1p(np.maximum(0., a[:,8]))
    age = np.log1p(np.maximum(0., a[:,2]))
    budget = np.abs(a[:,14])
    specificity = np.log1p((mods != 0).sum(1))
    signed = [f[v] - f[u] for f in (price, age, budget, seen, a[:,16], specificity)]
    signed += [abs(pv) - abs(pu), pv - pu, a[v,35] - a[u,35]]
    symmetric = [overlap, title[u] == title[v], a[u,4] == a[v,4], priced[u] & priced[v],
                 (a[u,9] > 0) & (a[u,9] == a[v,9]) & (a[u,13] == a[v,13]),
                 gap, rank + 1, distance, np.log1p(np.minimum(nu,nv)), np.log1p(b.sizes[q])]
    x = np.column_stack(signed + symmetric).astype(np.float32)
    return x, u, v, q, rank, distance, gap


def reverse(x):
    y = x.copy()
    y[:, :len(SIGNED)] *= -1
    return y


def samples(b, pairs):
    x, u, v, q, rank, distance, gap = pairs
    diff = b.d.y[v].astype(np.int8) - b.d.y[u].astype(np.int8)
    keep = diff != 0
    ideal = PreparedNDCG(b.d.group, b.d.item, b.d.y).ideal
    weight = abs(diff[keep]) * (DISC[rank[keep]] - DISC[(rank + distance)[keep]]) / ideal[q[keep]]
    assert np.all(weight > 0)
    return x[keep], diff[keep] > 0, weight, -.7*gap[keep]


def train(past, days):
    x, y, w, prior = (np.concatenate(rows) for rows in zip(*(past[j] for j in days)))
    y = np.r_[y, ~y]
    dataset = lgb.Dataset(np.concatenate((x, reverse(x))), label=y,
                          init_score=np.r_[prior, -prior], weight=np.tile(w / w.mean(), 2),
                          feature_name=FIELDS, params=PARAM)
    model = lgb.train(PARAM, dataset, num_boost_round=SPEC["trees"])
    return model, len(w)


def predict(z, pairs, model):
    x, u, v, q, rank, distance, gap = pairs
    idx = np.flatnonzero((distance == 1) & (gap <= .20))
    result = z.copy()
    if not len(idx):
        return result, 0
    x = x[idx]
    effect = .5 * (model.predict(x, raw_score=True, num_threads=1) -
                   model.predict(reverse(x), raw_score=True, num_threads=1))
    logit = -.7*gap[idx] + .35*effect
    keep = logit > 0
    idx = idx[keep]
    priority = (expit(logit[keep]) - .5) * (DISC[rank[idx]] - DISC[rank[idx]+1])
    order = np.lexsort((rank[idx], -priority, q[idx]))
    chosen = idx[order[np.r_[True, np.diff(q[idx][order]) != 0]]] if len(order) else idx
    upper, lower = u[chosen], v[chosen]
    result[upper], result[lower] = z[lower], z[upper]
    return result, len(chosen)


class Experiment:
    def __init__(self):
        self.past = {}

    def __call__(self,b,a,base,v):
        day = int(b.d.name)
        v67, _ = baseline(b,a,base,v)
        anchor = v67 + changes(b.d.group,a)[0]["two_days"]
        pairs = make_pairs(b,a,anchor)
        allowed = SPEC["schedule"][str(day)]
        score, n_train, swaps = anchor, 0, 0
        if allowed:
            assert max(allowed) <= day - 2
            model, n_train = train(self.past, allowed)
            score, swaps = predict(anchor, pairs, model)
            model.save_model(str(OUT / f"fit_day{day}.txt"))
        self.past[day] = samples(b, pairs)
        coverage = dict(day=day, training_dates=allowed, historical_informative_pairs=n_train,
                        eligible_pairs=len(pairs[0]), changed_queries=swaps,
                        positive_weight_pairs_for_future=len(self.past[day][1]))
        write(OUT / f"coverage_{day}.json",coverage)
        print(coverage,flush=True)
        return {"v67":v67, "v81":anchor, NAME:score}


def main():
    import json
    from v47.posterior import Boundary, frozen
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["evaluate","test"])
    mode = parser.parse_args().mode
    if mode == "test":
        model = lgb.Booster(model_file=str(OUT/"fit_test.txt"))
        b = Boundary("test", labels=False)
        a, base, _, v = frozen(b)
        v67,_ = baseline(b,a,base,v)
        anchor = v67 + changes(b.d.group,a)[0]["two_days"]
        score, n = predict(anchor,make_pairs(b,a,anchor),model)
        np.save(OUT / "pred_test.npy",score)
        print("Changed test queries",n)
        return
    run = Experiment()
    evaluate("v88/duel.py",SPEC,run,OUT,[NAME])
    stats = json.loads((OUT / "against_v81.json").read_text())[NAME]
    passed = (stats["fold_wins"] >= 3 and all(stats["days"][str(i)]["vs_v81"]["mean"] > 0 for i in (2,3,4))
              and all(stats[scope][k]["mean"] > 0 for scope in ("all","late") for k in ("vs_v81","weighted_vs_v81")))
    write(OUT / "decision.json",{"passed":passed,"name":NAME})
    if passed:
        model, n = train(run.past, SPEC["schedule"]["test"])
        model.save_model(str(OUT/"fit_test.txt"))
        print("Full training pairs",n)


if __name__ == "__main__":
    main()
