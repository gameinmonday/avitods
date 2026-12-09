"""Fit a three-outcome decision model and calibrate its two conditional logits."""
from time import monotonic

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
import torch.nn.functional as F


def _query_split(group, day, fit_mask, seed):
    """Choose calibration queries on the last allowed day, without reading labels."""
    allowed = np.flatnonzero(fit_mask)
    if not len(allowed):
        raise ValueError("The training window contains no rows")
    group = np.asarray(group)
    idx = np.argsort(group[allowed], kind="stable")
    rows = allowed[idx]
    ordered_group = group[rows]
    starts = np.r_[0, 1 + np.flatnonzero(ordered_group[1:] != ordered_group[:-1])]
    sizes = np.diff(np.r_[starts, len(rows)])
    query_ids = ordered_group[starts]
    if np.isin(group[~fit_mask], query_ids).any():
        raise ValueError("The fitting window splits a query")
    dates = np.asarray(day)[rows[starts]]
    latest = np.flatnonzero(dates == dates.max())
    count = min(max(1, int(round(0.20 * len(latest)))), len(starts) - 1)
    rng = np.random.default_rng(seed)
    held = np.zeros(len(starts), dtype=bool)
    held[rng.permutation(latest)[:count]] = True
    is_cal_row = np.repeat(held, sizes)
    return rows[~is_cal_row], sizes[~held], rows[is_cal_row], count, int(dates.max())


def _query_batches(sizes, target_rows, rng):
    """Shuffle whole queries, preserving every row and aligning gains to its query."""
    source_offsets = np.r_[0, np.cumsum(sizes)]
    order = rng.permutation(len(sizes))
    ordered_sizes = sizes[order]
    offsets = np.r_[0, np.cumsum(ordered_sizes)]
    shift = source_offsets[order] - offsets[:-1]
    row_positions = np.arange(offsets[-1]) + np.repeat(shift, ordered_sizes)
    first = 0
    while first < len(order):
        last = np.searchsorted(offsets, offsets[first] + target_rows, side="right") - 1
        last = max(first + 1, int(last))
        yield row_positions[offsets[first]:offsets[last]], order[first:last], ordered_sizes[first:last]
        first = last


def _normalized_gains(labels, sizes):
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    contacts = np.add.reduceat((labels == 3).astype(np.int32), starts)
    actions = np.add.reduceat((labels > 0).astype(np.int32), starts)
    cumulative = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(2, 12)))]
    ideal = 2.0 * cumulative[contacts.clip(max=10)] + cumulative[actions.clip(max=10)]
    gains = labels / np.repeat(np.maximum(ideal, 1.0), sizes)
    return gains.astype(np.float32), actions > 0


def _list_loss(scores, gains, query, count, active):
    top = scores.new_full((count,), -torch.inf)
    top.scatter_reduce_(0, query, scores.detach(), reduce="amax", include_self=True)
    shifted = scores - top[query]
    denominators = scores.new_zeros(count).scatter_add_(0, query, shifted.exp())
    log_probabilities = shifted - denominators[query].log()
    return -(gains * log_probabilities).sum() / max(1, active)


def _affine(logits, labels, slope_penalty, shift_penalty):
    """Fit monotone affine calibration, shrinking changes at the mean logit."""
    if not len(logits):
        return 1.0, 0.0
    raw = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    center = raw.mean()
    delta = raw - center

    def objective(params):
        slope, shift = params
        value = raw + (slope - 1.0) * delta + shift
        errors = expit(value) - labels
        loss = np.sum(np.logaddexp(0.0, value) - labels * value)
        loss += 0.5 * (slope_penalty * (slope - 1.0) ** 2 + shift_penalty * shift ** 2)
        gradient = np.array([errors @ delta + slope_penalty * (slope - 1.0),
                             errors.sum() + shift_penalty * shift])
        return loss, gradient

    result = minimize(objective, [1.0, 0.0], jac=True, method="L-BFGS-B",
                      bounds=[(0.1, 4.0), (-8.0, 8.0)], options={"maxiter": 60})
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise ValueError("Nonfinite calibration objective")
    slope, shift = result.x
    return float(slope), float(shift - (slope - 1.0) * center)


def fit(model, data, fit_mask, cfg, forward_rows):
    """Train in place; return calibration coefficients and split/training diagnostics."""
    began = monotonic()
    seed = int(cfg.get("seed", 20262))
    epochs = int(cfg.get("epochs", 3))
    batch_rows = int(cfg.get("batch_rows", 4096))
    lr = float(cfg.get("lr", 0.0012))
    if epochs < 1 or batch_rows < 1:
        raise ValueError("epochs and batch_rows must be positive")
    torch.set_num_threads(max(1, min(2, int(cfg.get("threads", 1)))))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1)
    fit_mask = np.asarray(fit_mask, dtype=bool)
    core, sizes, calibration_rows, calibration_queries, last_day = _query_split(
        data.group, data.day, fit_mask, seed
    )
    labels = np.asarray(data.y)[core]
    counts = np.asarray([(labels == value).sum() for value in (0, 1, 3)], dtype=np.int64)
    if counts.sum() != len(core):
        raise ValueError("Unexpected action class in training window")
    p_open = max(float(counts[1] + counts[2]) / len(core), 1.0 / len(core))
    target_gain, active = _normalized_gains(labels, sizes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.003)
    epoch_stats = []
    for epoch in range(epochs):
        start = monotonic()
        model.train()
        running = np.zeros(3, dtype=np.float64)
        batches = 0
        for positions, query_order, lengths in _query_batches(sizes, batch_rows, rng):
            rows = core[positions]
            opened, contact, auxiliary = (v.reshape(-1) for v in forward_rows(model, data, rows))
            values = torch.from_numpy(labels[positions])
            any_action = (values > 0).to(opened.dtype)
            did_contact = (values == 3).to(contact.dtype)
            # P(0) = 1-p_open, P(1) = p_open*(1-p_contact|open), P(3)=p_open*p_contact|open.
            # Both likelihood components get exactly the same normalization.
            nll = F.binary_cross_entropy_with_logits(opened, any_action, reduction="sum")
            conditional = F.binary_cross_entropy_with_logits(contact, did_contact, reduction="none")
            nll = (nll + (conditional * any_action).sum()) / (len(rows) * p_open)
            log_gain = F.logsigmoid(opened) + torch.log1p(2.0 * torch.sigmoid(contact))
            query_index = torch.from_numpy(np.repeat(np.arange(len(lengths), dtype=np.int64), lengths))
            rank = _list_loss(log_gain, torch.from_numpy(target_gain[positions]),
                              query_index, len(lengths), int(active[query_order].sum()))
            raw_aux = np.asarray(data.x[rows, 0], dtype=np.float32)
            target_aux = torch.from_numpy(np.nan_to_num(raw_aux, nan=0.0, posinf=6.0, neginf=-6.0).clip(-6, 6))
            huber = F.smooth_l1_loss(auxiliary, target_aux)
            loss = nll + 0.55 * rank + 0.18 * huber
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            optimizer.step()
            running += [float(nll.detach()), float(rank.detach()), float(huber.detach())]
            batches += 1
        averages = running / batches
        stat = {"epoch": epoch + 1, "batches": batches, "seconds": round(monotonic() - start, 3),
                "nll_scaled": float(averages[0]), "listwise_loss": float(averages[1]),
                "aux_huber": float(averages[2])}
        epoch_stats.append(stat)
        print("decision model training", stat, flush=True)

    model.eval()
    cal_open = np.empty(len(calibration_rows), dtype=np.float32)
    cal_contact = np.empty_like(cal_open)
    with torch.inference_mode():
        for start in range(0, len(calibration_rows), batch_rows):
            rows = calibration_rows[start:start + batch_rows]
            open_logits, contact_logits, _ = forward_rows(model, data, rows)
            cal_open[start:start + len(rows)] = open_logits.reshape(-1).cpu().numpy()
            cal_contact[start:start + len(rows)] = contact_logits.reshape(-1).cpu().numpy()
    cal_y = np.asarray(data.y)[calibration_rows]
    opened = cal_y > 0
    open_slope, open_intercept = _affine(cal_open, opened, 2.0, 0.1)
    contact_slope, contact_intercept = _affine(cal_contact[opened], cal_y[opened] == 3, 10.0, 0.5)
    calibration = {"open_slope": open_slope, "open_intercept": open_intercept,
                   "contact_slope": contact_slope, "contact_intercept": contact_intercept}
    metadata = {"seed": seed, "epochs": epochs, "lr": lr, "batch_rows": batch_rows,
                "fit_rows": int(len(core)), "fit_queries": int(len(sizes)),
                "cal_rows": int(len(calibration_rows)), "cal_queries": int(calibration_queries),
                "cal_day": last_day,
                "cal_class_counts": [int((cal_y == value).sum()) for value in (0, 1, 3)],
                "class_counts": counts.tolist(), "class_prior": (counts / len(core)).tolist(),
                "epoch_stats": epoch_stats, "seconds": round(monotonic() - began, 3)}
    return calibration, metadata
