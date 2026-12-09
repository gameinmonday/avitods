"""Corpus-independent numeric and per-search features for the small neural ranker."""
import numpy as np
import pandas as pd

RAW_COLUMNS = [
    "pctr", "price", "item_age_days", "user_known", "user_history_present",
    "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
    "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]

_FEATURES = [
    "pctr_z", "pctr_log_odds", "pctr_percentile", "pctr_gap_to_best", "pctr_fraction_best",
    "mean_pctr", "std_pctr", "log_price", "price_percentile", "price_z", "price_log_gap",
    "price_spread", "price_vs_top_pctr", "log_age", "age_percentile", "age_z", "age_spread",
    "query_size_log", "location_share", "dominant_location_share", "location_pctr_gap",
    "location_known", "category_known", "user_known", "user_history_present", "views_log",
    "item_views_log", "seen_item", "item_view_share", "category_views_log", "category_view_share",
    "item_recency", "category_recency", "recent_item_vs_category", "seen_item_query_share",
    "user_median_price_log", "budget_present", "price_vs_budget", "abs_price_vs_budget",
    "budget_distance_percentile", "query_length", "title_length", "query_coverage",
    "title_precision", "ordered_coverage", "all_query_terms", "first_match_strength",
    "trigram", "coverage_percentile", "trigram_percentile", "trigram_gap_to_best",
    "lexical_minus_pctr_percentile", "price_vs_best_match", "mean_query_coverage",
    "title_precision_percentile",
]


def numeric_features(raw, group, lexical, category, location):
    """Return one finite float16 feature row per input row, in the same order."""
    n = len(group)
    result = np.empty((n, len(_FEATURES)), dtype=np.float16)
    if n == 0:
        return result, list(_FEATURES)
    codes, unique = pd.factorize(group, sort=False, use_na_sentinel=False)
    g = codes.astype(np.int32, copy=False)
    ng = len(unique)
    del codes, unique
    group_n = np.bincount(g, minlength=ng)
    column = 0

    def put(name, value):
        nonlocal column
        if _FEATURES[column] != name:
            raise RuntimeError(f"Unexpected feature order for {name}")
        a = np.asarray(value, dtype=np.float32)
        result[:, column] = np.nan_to_num(np.clip(a, -20.0, 20.0), nan=0.0)
        column += 1

    def source(mapping, name):
        a = np.asarray(mapping[name], dtype=np.float32)
        if a.shape != (n,):
            raise ValueError(f"{name} must have one value per input row")
        return np.where(np.isfinite(a), a, np.nan)

    def positive_log(a):
        return np.log1p(np.maximum(a, 0))

    def moments(a):
        ok = np.isfinite(a)
        v = np.where(ok, a, 0)
        count = np.maximum(1, np.bincount(g, weights=ok, minlength=ng))
        mean = np.bincount(g, weights=v, minlength=ng) / count
        second = np.bincount(g, weights=v.astype(np.float64) ** 2, minlength=ng) / count
        std = np.sqrt(np.maximum(0, second - mean ** 2))
        return mean.astype(np.float32), std.astype(np.float32)

    def maximum(a):
        out = np.full(ng, -np.inf, dtype=np.float32)
        np.fmax.at(out, g, a)
        return np.where(np.isfinite(out), out, np.nan)

    def percentile(a):
        ranked = pd.Series(a, copy=False).groupby(g, sort=False).rank(method="average", pct=True)
        return ranked.to_numpy(dtype=np.float32)

    def top_value(reference, value):
        # Average over tied winners and skip missing values on both sides.
        chosen = np.isfinite(reference) & np.isfinite(value) & (reference == maximum(reference)[g])
        sums = np.bincount(g, weights=np.where(chosen, value, 0), minlength=ng)
        counts = np.bincount(g, weights=chosen, minlength=ng)
        return np.divide(sums, counts, out=np.full(ng, np.nan), where=counts > 0).astype(np.float32)

    p = source(raw, "pctr").clip(0, 1)
    p_mean, p_std = moments(p)
    p_max = maximum(p)[g]
    p_pct = percentile(p)
    put("pctr_z", ((p - p_mean[g]) / np.maximum(p_std[g], 1e-6)).clip(-4, 5))
    pc = p.clip(.0005, .9995)
    put("pctr_log_odds", np.log(pc / (1 - pc)) / 3)
    put("pctr_percentile", p_pct)
    put("pctr_gap_to_best", (p - p_max) * 4)
    put("pctr_fraction_best", p / np.maximum(p_max, 1e-6))
    put("mean_pctr", p_mean[g] * 3)
    put("std_pctr", p_std[g] * 5)

    price = positive_log(source(raw, "price"))
    price_mean, price_std = moments(price)
    put("log_price", price / 4 - 2)
    put("price_percentile", percentile(price))
    put("price_z", ((price - price_mean[g]) / np.maximum(price_std[g], .0001)).clip(-4, 4))
    put("price_log_gap", (price - price_mean[g]).clip(-6, 6) / 2)
    put("price_spread", price_std[g].clip(0, 5))
    put("price_vs_top_pctr", (price - top_value(p, price)[g]).clip(-6, 6) / 2)
    age = positive_log(source(raw, "item_age_days"))
    age_mean, age_std = moments(age)
    put("log_age", age / 2 - 2)
    put("age_percentile", percentile(age))
    put("age_z", ((age - age_mean[g]) / np.maximum(age_std[g], .0001)).clip(-4, 4))
    put("age_spread", age_std[g].clip(0, 5))
    put("query_size_log", np.log1p(group_n[g]) / 2)
    del age

    loc = np.asarray(location)
    cat = np.asarray(category)
    if loc.shape != (n,) or cat.shape != (n,):
        raise ValueError("category and location must have one value per input row")
    loc_ok = np.isfinite(loc) & (loc >= 0)
    loc_codes, distinct_locs = pd.factorize(np.where(loc_ok,loc,-1),sort=False)
    pair, _ = pd.factorize(g.astype(np.int64) * len(distinct_locs) + loc_codes, sort=False)
    del loc_codes, distinct_locs
    counts = np.bincount(pair)
    share = (counts[pair] / group_n[g]).astype(np.float32)
    put("location_share", np.where(loc_ok, share, 0))
    put("dominant_location_share", maximum(np.where(loc_ok, share, 0))[g])
    location_sum = np.bincount(pair, weights=np.nan_to_num(p))
    location_n = np.bincount(pair, weights=np.isfinite(p))
    location_mean = location_sum / np.maximum(1, location_n)
    put("location_pctr_gap", np.where(loc_ok, location_mean[pair] - p_mean[g], 0) * 4)
    put("location_known", loc_ok)
    put("category_known", np.isfinite(cat) & (cat >= 0))
    del pair, share, location_sum, location_n, location_mean

    put("user_known", source(raw, "user_known").clip(0, 1))
    put("user_history_present", source(raw, "user_history_present").clip(0, 1))
    views = source(raw, "user_views_7d")
    item_views = source(raw, "user_item_views_7d")
    cat_views = source(raw, "user_logcat_views_7d")
    seen = (item_views > 0).astype(np.float32)
    put("views_log", positive_log(views) / 3)
    put("item_views_log", positive_log(item_views))
    put("seen_item", seen)
    put("item_view_share", (item_views / np.maximum(views, 1)).clip(0, 1))
    put("category_views_log", positive_log(cat_views) / 2)
    put("category_view_share", source(raw, "user_logcat_view_share_7d").clip(0, 1))
    ih = source(raw, "user_item_hours_since_view")
    ch = source(raw, "user_logcat_hours_since_view")
    ir = np.where((ih >= 0) & (seen > 0), 1 / (1 + np.maximum(ih, 0) / 24), 0)
    cr = np.where((ch >= 0) & (cat_views > 0), 1 / (1 + np.maximum(ch, 0) / 24), 0)
    put("item_recency", ir)
    put("category_recency", cr)
    put("recent_item_vs_category", ir - cr)
    put("seen_item_query_share", (np.bincount(g,weights=seen) / group_n)[g])
    median = source(raw, "user_logcat_median_view_price_7d")
    rel = source(raw, "price_vs_user_logcat_median_7d")
    put("user_median_price_log", np.where(np.isfinite(median), positive_log(median) / 4 - 2, 0))
    put("budget_present", np.isfinite(rel))
    put("price_vs_budget", rel.clip(-6, 6) / 2)
    put("abs_price_vs_budget", np.abs(rel).clip(0, 6) / 2)
    put("budget_distance_percentile", percentile(np.abs(rel)))

    qlen = source(lexical, "q_len")
    tlen = source(lexical, "t_len")
    coverage = source(lexical, "q_cover").clip(0, 1)
    precision = source(lexical, "t_precision").clip(0, 1)
    trigram = source(lexical, "trigram").clip(0, 1)
    put("query_length", positive_log(qlen) / 2)
    put("title_length", positive_log(tlen) / 2)
    put("query_coverage", coverage)
    put("title_precision", precision)
    put("ordered_coverage", source(lexical, "order_cover").clip(0, 1))
    put("all_query_terms", source(lexical, "all_cover").clip(0, 1))
    pos = source(lexical, "q_first_pos")
    put("first_match_strength", np.where((coverage > 0) & (pos >= 0), 1 / (1 + np.maximum(pos, 0)), 0))
    put("trigram", trigram)
    cov_pct = percentile(coverage)
    tri_pct = percentile(trigram)
    put("coverage_percentile", cov_pct)
    put("trigram_percentile", tri_pct)
    put("trigram_gap_to_best", trigram - maximum(trigram)[g])
    put("lexical_minus_pctr_percentile", .5 * cov_pct + .5 * tri_pct - p_pct)
    put("price_vs_best_match", (price - top_value(.6*coverage + .4*trigram, price)[g]).clip(-6, 6) / 2)
    put("mean_query_coverage", moments(coverage)[0][g])
    put("title_precision_percentile", percentile(precision))
    if column != result.shape[1]:
        raise RuntimeError("Incomplete numeric feature matrix")
    return result, list(_FEATURES)
