"""Nonnegative listwise stack with quadratic shrinkage towards the old ensemble."""
import numpy as np
from scipy.optimize import minimize

from evaluate import paired_delta


L2 = .025
MIN_GAIN_OVER_GREEDY = .0005
MIN_FOLD_WINS = 3


def fit_softmax(x, sizes, gains, prior):
    starts = np.r_[0, sizes.cumsum()[:-1]]
    query_mass = np.add.reduceat(gains, starts)
    row_mass = np.repeat(query_mass, sizes)
    n_queries = len(starts)

    def loss_grad(beta):
        logits = np.einsum("ij,j->i", x, beta)
        logits -= np.repeat(np.maximum.reduceat(logits, starts), sizes)
        exps = np.exp(logits)
        sums = np.add.reduceat(exps, starts)
        prob = exps / np.repeat(sums, sizes)
        loss = (np.einsum("i,i->", query_mass, np.log(sums))
                - np.einsum("i,i->", gains, logits)) / n_queries
        derivative = (prob * row_mass - gains) / n_queries
        grad = np.einsum("ij,i->j", x, derivative)
        diff = beta - prior
        return float(loss + .5 * L2 * np.dot(diff, diff)), grad + L2 * diff

    result = minimize(loss_grad, prior, jac=True, method="L-BFGS-B",
                      bounds=[(0., None)] * len(prior),
                      options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 200})
    if not result.success:
        raise RuntimeError(f"stack optimizer: {result.message}")
    return result.x, float(result.fun)


def compare_stack(metric, base_names, columns, matched, blend):
    """Fit on each fold complement; use exactly the greedy selector's held-out query IDs."""
    names = [*base_names, *sorted(columns.keys() - set(base_names))]
    prior = np.zeros(len(names))
    prior[:2] = (.4, .6)
    eligible = metric.ideal > 0
    sizes = metric.sizes[eligible]
    eligible_rows = np.repeat(eligible, metric.sizes)
    x = np.column_stack([columns[name][eligible_rows] for name in names])
    gains = metric.y[eligible_rows] / np.repeat(metric.ideal[eligible], sizes)
    query_fold = matched["fold"]

    def model(training):
        rows = np.repeat(training, sizes)
        beta, loss = fit_softmax(x[rows], sizes[training], gains[rows], prior)
        # Positive rescaling preserves all rankings. A zero model falls back
        # to the coefficient prior and keeps the previous deterministic order.
        normalized = beta / beta.sum() if beta.sum() > 0 else prior
        weights = {name: float(w) for name, w in zip(names, normalized) if w > 0}
        details = {"coefficients": dict(zip(names, beta.tolist())), "weights": weights, "loss": loss}
        values = metric.per_query(blend(columns, weights))[eligible]
        return details, values

    oof = np.empty_like(matched["old"])
    folds = []
    for fold in np.unique(query_fold):
        holdout = query_fold == fold
        fit, per = model(~holdout)
        oof[holdout] = per[holdout]
        folds.append({"fold": int(fold), **fit, "n_queries": int(holdout.sum()),
                      "delta_to_old": float((per[holdout] - matched["old"][holdout]).mean()),
                      "delta_to_greedy": float((per[holdout] - matched["greedy"][holdout]).mean())})
    over_old = paired_delta(oof, matched["old"])
    over_greedy = paired_delta(oof, matched["greedy"])
    wins = sum(d["delta_to_greedy"] > 0 for d in folds)
    accepted = bool(over_old["mean"] > 0 and over_greedy["mean"] >= MIN_GAIN_OVER_GREEDY
                    and wins >= MIN_FOLD_WINS)
    full, full_per = model(np.ones(len(sizes), dtype=bool))
    report = {"l2": L2, "prior": dict(zip(names, prior.tolist())),
              "min_delta_to_greedy": MIN_GAIN_OVER_GREEDY, "min_fold_wins": MIN_FOLD_WINS,
              "accepted": accepted, "fold_wins_over_greedy": wins, "folds": folds, "full": full,
              "day3_in_sample": float(full_per.mean()), "day3_oof": float(oof.mean()),
              "oof_minus_old": over_old, "oof_minus_greedy": over_greedy}
    return report, oof
