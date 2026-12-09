"""Fit metric-aware LightGBM models on contiguous search groups."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import gc
import json
from pathlib import Path
import numpy as np
import lightgbm as lgb

ROOT = Path(__file__).resolve().parent
DISCOUNT = 1 / np.log2(np.arange(2, 12))
CUM_DISCOUNT = np.r_[0., DISCOUNT.cumsum()]


def group_sizes(query):
    return np.diff(np.r_[0, 1 + np.flatnonzero(query[1:] != query[:-1]), len(query)]).astype("int32")


def idcg_for_groups(y, groups):
    starts = np.r_[0, groups.cumsum()[:-1]]
    num_contact = np.add.reduceat((y == 3).astype("int32"), starts)
    num_engaged = np.add.reduceat((y > 0).astype("int32"), starts)
    return 2 * CUM_DISCOUNT[np.minimum(num_contact, 10)] + CUM_DISCOUNT[np.minimum(num_engaged, 10)]


def active_indices(y, groups):
    idcg = idcg_for_groups(y, groups)
    # Requests with every label tied also have zero gradients.
    active = (idcg > 0) & (groups > 1)
    return np.flatnonzero(np.repeat(active, groups)), groups[active], idcg[active]


class FeatureBlocks:
    def __init__(self, cache, source, extras):
        part = 'test' if source == 'test' else 'train'
        names = json.loads((cache / 'names.json').read_text())
        self.blocks = []
        self.names = []
        self.cats = []
        def block(name, columns, mapping):
            data = np.load(cache / name, mmap_mode='r')
            if data.ndim != 2 or data.shape[1] != len(columns):
                raise ValueError(f'Feature block {name} has the wrong number of columns.')
            self.blocks.append((data, mapping))
            self.names.extend(columns)
        global_rows = np.flatnonzero(np.load(cache / 'valid_mask.npy')) if source == 'valid' else None
        block(f'X_{part}.npy', names, global_rows)
        for extra in extras:
            split = source if extra == 'history' else part
            mapping = None if extra == 'history' else global_rows
            columns = json.loads((cache / f'{extra}_names.json').read_text())
            block(f'{extra}_{split}.npy', columns, mapping)
        self.cats = [n for n in self.names if n in ('category','location_id','location_code','category_code')]
        if len(set(self.names)) != len(self.names):
            raise ValueError('Feature names must be unique.')

    def gather(self, rows):
        result = np.empty((rows.size, len(self.names)), dtype=np.float32)
        start = 0
        for data, mapping in self.blocks:
            col = slice(start, start + data.shape[1])
            for i in range(0, len(rows), 80_000):
                selection = rows[i:i + 80_000]
                if mapping is not None:
                    selection = mapping[selection]
                result[i:i + len(selection), col] = data[selection]
            start += data.shape[1]
        return result

    def prior_inputs(self, rows):
        # The click model is an informative prior for the relative ranking,
        # particularly when labels are sparse. Calibrate its scale on train.
        base, mapping = self.blocks[0]
        if mapping is not None:
            rows = mapping[rows]
        pctr = base[rows, self.names.index('pctr')].clip(.0005, .99)
        pct = base[rows, self.names.index('pctr_pct')]
        z = base[rows, self.names.index('pctr_z')].clip(-3, 5)
        inputs = np.column_stack([np.log(pctr), pct, z])
        return np.nan_to_num(inputs).astype('float64')

    def predict(self, model, n, prior=None):
        out = np.empty(n, dtype=np.float32)
        for start in range(0, n, 65_536):
            end = min(start + 65_536, n)
            rows = np.arange(start, end)
            pred = model.predict(self.gather(rows), num_threads=2)
            if prior is not None:
                pred += self.prior_inputs(rows) @ prior
            out[start:end] = pred
        return out


def make_dataset(X, row_ids, y, groups, method, reference=None, prior=None):
    idx, groups, idcg = active_indices(y, groups)
    target = y[idx]
    weight = None
    if method == 'xentropy':
        # The contest uses linear gain divided by this request's ideal DCG.
        target = target.astype('float32') / 3
        weight = np.repeat((1 / idcg).astype('float32'), groups)
    dataset = lgb.Dataset(
        X.gather(row_ids[idx]), label=target, weight=weight, group=groups,
        feature_name=X.names, categorical_feature=X.cats, reference=reference,
        params=dict(max_bin=127, min_data_in_leaf=170, feature_pre_filter=False,
                    num_threads=2, verbosity=-1),
    )
    dataset.construct()
    if prior is not None:
        dataset.set_init_score(X.prior_inputs(row_ids[idx]) @ prior)
    return dataset


def softmax_arrays(y, groups):
    sizes = np.asarray(groups)
    starts = np.r_[0, sizes.cumsum()[:-1]]
    gains = y / np.repeat(np.maximum(idcg_for_groups(y, sizes), 1.), sizes)
    totals = np.add.reduceat(gains, starts)
    def softmax(scores):
        maxima = np.maximum.reduceat(scores, starts)
        exp = np.exp(scores - np.repeat(maxima, sizes))
        norms = np.repeat(np.add.reduceat(exp, starts), sizes)
        return exp / norms
    return gains, np.repeat(totals, sizes), softmax


def fit_prior(X, row_ids, y, groups):
    from scipy.optimize import minimize
    idx, nonempty, _ = active_indices(y, groups)
    features = X.prior_inputs(row_ids[idx])
    gains, totals, softmax = softmax_arrays(y[idx], nonempty)
    def loss_grad(coef):
        prob = softmax(features @ coef)
        loss = -(gains * np.log(np.maximum(prob, 1e-30))).sum() / len(nonempty)
        grad = features.T @ (prob * totals - gains) / len(nonempty)
        return loss + .0005 * np.dot(coef, coef), grad + .001 * coef
    out = minimize(loss_grad, np.zeros(features.shape[1]), jac=True, method='L-BFGS-B')
    print('pctr prior calibration', out.x, flush=True)
    return out.x


def run_model(train, valid, method, rounds, early_stop, smooth=False):
    if method == 'lambda':
        objective = 'lambdarank'
        metric = 'ndcg'
    elif method == 'softmax':
        gains, totals, softmax = softmax_arrays(train.get_label(), train.get_group())
        def objective(raw, _):
            p = softmax(raw)
            hess = np.maximum(1e-6, totals * p * (1 - p))
            return totals * p - gains, hess
        metric = 'None'
    else:
        objective = 'cross_entropy' 
        metric = 'None'
    params = dict(
        objective=objective, metric=metric, label_gain=[0, 1, 2, 3],
        ndcg_eval_at=[10], lambdarank_truncation_level=13,
        learning_rate=.055, num_leaves=31, min_data_in_leaf=170,
        feature_pre_filter=False, max_bin=127, lambda_l2=8, feature_fraction=.85,
        min_data_per_group=80, cat_smooth=30, cat_l2=12, max_cat_threshold=24,
        num_threads=2, seed=514, force_col_wise=True, verbosity=-1,
    )
    if smooth:
        params.update(num_leaves=15, min_data_in_leaf=400, lambda_l2=25,
                      feature_fraction=.80, bagging_fraction=.85, bagging_freq=1)
    feval = None
    if valid is not None and method in ('xentropy', 'softmax'):
        # Convert fractional CE labels back to the contest gains.
        groups = valid.get_group()
        labels = valid.get_label()
        if method == 'xentropy':
            labels = (labels * 3).round()
        starts = np.r_[0, groups.cumsum()[:-1]]
        ideal = idcg_for_groups(labels, groups)
        shape = (len(groups), int(groups.max()))
        ids = np.repeat(np.arange(len(groups)), groups)
        columns = np.arange(len(labels)) - np.repeat(starts, groups)
        def feval(pred, _):
            matrix = np.full(shape, -np.inf, dtype=np.float64)
            matrix[ids, columns] = pred
            top = np.argsort(-matrix, axis=1, kind='stable')[:, :10]
            possible = top < groups[:, None]
            values = labels[np.minimum(starts[:, None] + top, len(labels) - 1)]
            score = ((values * possible * DISCOUNT[:top.shape[1]]).sum(axis=1) / ideal).mean()
            return ('ndcg10', float(score), True)
    callbacks = [lgb.log_evaluation(period=20)]
    if valid is not None:
        callbacks.append(lgb.early_stopping(early_stop, first_metric_only=True))
    return lgb.train(params, train, num_boost_round=rounds,
                     valid_sets=[valid] if valid is not None else None,
                     feval=feval, callbacks=callbacks)


def main():
    import argparse
    from evaluate import PreparedNDCG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['lambda', 'xentropy','softmax'], default='lambda')
    parser.add_argument('--mode', choices=['validate', 'final'], default='validate')
    parser.add_argument('--extras', nargs='*', choices=['text','history','relative','context','latent'], default=['text','history','relative'])
    parser.add_argument('--rounds', type=int, default=400)
    parser.add_argument('--patience', type=int, default=45)
    parser.add_argument('--name', default='boost')
    parser.add_argument('--smooth', action='store_true')
    args = parser.parse_args()
    cache = ROOT / 'cache'
    load = lambda name: np.load(cache / f'{name}.npy', mmap_mode='r')
    all_y = load('y_train')
    all_g = load('g_train')
    validate = args.mode == 'validate'
    if validate:
        all_days = load('day_train')
        all_items = load('item_train')
        valid_mask = load('valid_mask')
    X = FeatureBlocks(cache, 'train', args.extras)
    train_rows = np.flatnonzero(~valid_mask) if validate else np.arange(len(all_y))
    train_groups = group_sizes(all_g[train_rows])
    prior = fit_prior(X, train_rows, all_y[train_rows], train_groups) if args.method == 'softmax' else None
    train = make_dataset(X, train_rows, all_y[train_rows], train_groups, args.method, prior=prior)
    print(f'{args.mode} {args.method}, training {train.num_data()} rows, {len(X.names)} features', flush=True)
    valid = None
    if validate:
        validation = FeatureBlocks(cache, 'valid', args.extras)
        tune_mask = all_days[valid_mask] == 3
        tune_rows = np.flatnonzero(tune_mask)
        real_rows = np.flatnonzero(valid_mask)[tune_rows]
        valid = make_dataset(validation, tune_rows, all_y[real_rows], group_sizes(all_g[real_rows]),
                             args.method, reference=train, prior=prior)
    model = run_model(train, valid, args.method, args.rounds, args.patience, args.smooth)
    del train, valid
    gc.collect()
    stage = 'valid' if validate else 'test'
    if validate:
        prediction = validation.predict(model, int(valid_mask.sum()), prior)
        metric = PreparedNDCG(all_g[real_rows], all_items[real_rows], all_y[real_rows])
        score = metric.mean(prediction[tune_mask])
        print(f'day 3 NDCG {score:.8f} best iteration {model.best_iteration}', flush=True)
        summary = dict(tune=score, rounds=model.best_iteration, method=args.method, extras=args.extras, smooth=args.smooth)
        (cache / f'{args.name}_params.json').write_text(json.dumps(summary))
    else:
        test = FeatureBlocks(cache, 'test', args.extras)
        prediction = test.predict(model, len(load('g_test')), prior)
    path = cache / f'pred_{args.name}_{stage}.npy'
    np.save(path, prediction)
    imp = model.feature_importance(importance_type='gain')
    print('top features', [(X.names[j], round(imp[j])) for j in np.argsort(imp)[-15:][::-1]], flush=True)
    print(path, prediction.shape, flush=True)


if __name__ == '__main__':
    main()
