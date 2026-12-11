"""Joint cluster Gaussian-multiplier intervals for the published V45 comparison."""
import os
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results_v45/multiplicity"
KEY = ["day", "query_index"]
REFS = {1: "99/1", 21: "V15", 92: "V40"}
TARGETS = {95: "V41 global_only", 109: "V45 catalog"}
SEED = 450312
DRAWS = 99999
ROUND_TOL = 5.1e-11


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def reconstruct():
    """Recover three historical releases without query tables from fixed files."""
    from evaluate import PreparedNDCG, standardize_by_query
    from v9.fusion import Features
    from v10.tiny_contacts import probabilities
    recipe = json.loads((ROOT / "results_v9/fusion/choice.json").read_text())["recipe"]
    tiny = json.loads((ROOT / "results_v10/tiny_contacts/choice.json").read_text())["recipe"]
    assert tiny == {"family": "constant", "w": 0}
    frames = []
    for day in range(5):
        features = Features(day, labels=True)
        d = features.d
        m = PreparedNDCG(d.group, d.item, d.y)
        keep = m.ideal > 0
        p = probabilities(d)
        score = .99 * features.v3 + .01 * standardize_by_query(d.group, p[:, 1])
        frames.append(pd.DataFrame({
            "day": day, "query_index": m.group_ids[keep],
            "v9_rrf": m.per_query(features.predict(recipe))[keep],
            "v9_neural": m.per_query(np.load(ROOT / f"results_v9/neural/day{day}.npy"))[keep],
            "v10_tiny": m.per_query(score)[keep],
        }))
        del features, d, m, score, p
    return pd.concat(frames, ignore_index=True)


def collect():
    releases = pd.read_csv(ROOT / "results_v45/comparison.csv", sep=";", decimal=",")
    expected = releases[[f"День {d}" for d in range(5)] + ["Итого дни 0–4"]].to_numpy()
    published_late = releases["Итого дни 3–4"].to_numpy()
    canon = read(ROOT / "results_all_days/per_query.csv.gz").set_index(KEY).sort_index()
    days = canon.index.get_level_values("day").to_numpy()
    late = days >= 3
    assert np.bincount(days).tolist() == [6577, 6422, 5958, 5938, 6397]
    special = {
        21: ("results_v15/metric/per_query.csv.gz", "candidate"),
        33: ("results_v19/offer/per_query.csv.gz", "zero"),
        37: ("results_v20/recent/per_query.csv.gz", "flat"),
        38: ("results_v20/recent/per_query.csv.gz", "partial"),
        92: ("results_v40/implicit/per_query.csv.gz", "implicit"),
        95: ("results_v41/title/per_query.csv.gz", "global_only"),
        109: ("results_v45/catalog/per_query.csv.gz", "catalog"),
    }
    found, provenance = {}, {}

    def register(frame, source):
        if any(c in frame for c in ("retention", "rate")):
            return
        frame = frame.set_index(KEY).sort_index()
        if not frame.index.equals(canon.index):
            raise ValueError(f"Query keys mismatch: {source}")
        for col in frame.select_dtypes("number"):
            y = frame[col].to_numpy()
            if not np.isfinite(y).all() or y.min() < -1e-14 or y.max() > 1 + 1e-14:
                continue
            means = [y[days == d].mean() for d in range(5)] + [y.mean()]
            errors = np.max(np.abs(expected - means), axis=1)
            for idx in np.flatnonzero(errors <= ROUND_TOL):
                if idx in special and special[idx] != (source, col):
                    continue
                vals = y[late]
                if abs(vals.mean() - published_late[idx]) > 1.1e-10:
                    raise ValueError(f"Published late aggregate mismatch: {idx}")
                if idx in found:
                    np.testing.assert_allclose(found[idx], vals, atol=2e-13, rtol=0)
                    continue
                found[idx] = vals.copy()
                provenance[idx] = dict(source=source, column=col,
                                       max_abs_error_day_and_all=float(errors[idx]),
                                       late_abs_error=abs(vals.mean() - published_late[idx]))

    register(canon.reset_index(), "results_all_days/per_query.csv.gz")
    for p in sorted(ROOT.glob("results_v*/*/per_query.csv.gz")):
        if 9 <= int(p.relative_to(ROOT).parts[0].split("v")[-1]) <= 45:
            if p.parent.name in ("thinning", "validation", "uncertainty"):
                continue
            register(read(p), str(p.relative_to(ROOT)))
    for base in ("results_v9/boost", "results_v11/short_glm"):
        register(pd.concat([read(ROOT / base / f"queries_day{d}.csv.gz") for d in range(5)]),
                 base + "/queries_day{0..4}.csv.gz")
    register(reconstruct(), "reconstructed from archived V9/V10 release scores and fixed recipes")
    registry = pd.concat([releases.iloc[:, :2], pd.DataFrame(provenance).T], axis=1)
    registry.index.name = "published_index"
    registry.to_csv(OUT / "coverage.csv")
    missing = [str(releases.iloc[i, 0]) + " " + str(releases.iloc[i, 1])
               for i in range(len(releases)) if i not in found]
    clusters = read(ROOT / "results_v21/audit/clusters.csv.gz").set_index(KEY)
    assert clusters.index.is_unique
    late_clusters = clusters.loc[canon.index[late], "component"]
    codes = pd.factorize(pd.MultiIndex.from_arrays([days[late], late_clusters]))[0]
    assert codes.max() + 1 == 7045 and late.sum() == 12335 and not late_clusters.isna().any()
    idx = sorted(found)
    return idx, np.column_stack([found[i] for i in idx]), codes, missing, provenance


def evaluate(idx, y, groups):
    n, k = y.shape
    count = groups.max() + 1
    means = y.mean(axis=0)
    u = np.column_stack([np.bincount(groups, row - avg, minlength=count)
                         for row, avg in zip(y.T, means)])
    positions = [idx.index(b) for b in REFS]
    norms = [np.linalg.norm(u - u[:, [base]], axis=0) for base in positions]
    # g.T @ u for iid standard Gaussian cluster multipliers has covariance u.T @ u.
    # Factor once to sample that exact joint law, retaining covariance across baselines.
    eig, v = np.linalg.eigh(u.T @ u)
    factor = (v * np.sqrt(np.maximum(eig, 0))).T
    rng = np.random.default_rng(SEED)
    maxima = np.zeros((DRAWS, len(positions)))
    for start in range(0, DRAWS, 512):
        block = maxima[start:start+512]
        draw = rng.standard_normal((len(block), k)) @ factor
        for j, (base, norm) in enumerate(zip(positions, norms)):
            nonzero = norm > 1e-11
            block[:, j] = (np.abs(draw[:, nonzero] - draw[:, [base]]) / norm[nonzero]).max(axis=1)
    joint = maxima.max(axis=1)
    q = lambda series: float(np.quantile(series, .95, method="higher"))
    output = []
    for model, name in TARGETS.items():
        pos = idx.index(model)
        for j, (rid, reference) in enumerate(REFS.items()):
            base = positions[j]
            se = np.sqrt(count / (count - 1)) * norms[j][pos] / n
            delta = means[pos] - means[base]
            obs = abs(delta) / se
            raw_p = 2 * t.sf(obs, df=count-1)
            row = dict(model=name, reference=reference, ndcg=means[pos],
                       reference_ndcg=means[base], delta=delta, cluster_se=se, raw_p=raw_p)
            for label, crit, p in [
                ("unadjusted", t.ppf(.975, count-1), raw_p),
                ("max_t_reference", q(maxima[:, j]), (1 + (maxima[:, j] >= obs).sum())/(DRAWS+1)),
                ("max_t_joint", q(joint), (1 + (joint >= obs).sum())/(DRAWS+1)),
                ("bonferroni_110", t.ppf(1-.025/110, count-1), min(1, 110*raw_p)),
                ("bonferroni_330", t.ppf(1-.025/330, count-1), min(1, 330*raw_p))]:
                row.update({label+"_p": p, label+"_lo": delta-crit*se, label+"_hi": delta+crit*se})
            output.append(row)
    # The two retrospectively highlighted releases can also be compared directly.
    # Any pair in the published table could have been chosen, so protect all pairs.
    first, second = idx.index(109), idx.index(95)
    direct = means[first] - means[second]
    direct_se = np.linalg.norm(u[:, first] - u[:, second]) * np.sqrt(count/(count-1)) / n
    m_pairs = 110 * 109 // 2
    direct_t = abs(direct) / direct_se
    direct_crit = t.ppf(1 - .025/m_pairs, count-1)
    exploratory = dict(model="V45 catalog", reference="V41 global_only", delta=direct,
                       cluster_se=direct_se, bonferroni_pairs=m_pairs,
                       all_pairs_ci95=[direct-direct_crit*direct_se, direct+direct_crit*direct_se],
                       all_pairs_p=min(1., m_pairs*2*t.sf(direct_t, count-1)))
    return pd.DataFrame(output), dict(direct_exploratory_comparison=exploratory,
        joint_critical_95=q(joint),
        critical_95_by_reference={name:q(maxima[:, j]) for j, name in enumerate(REFS.values())},
        nonconstant_contrasts_by_reference={name:int((norm > 1e-11).sum()) for name, norm in zip(REFS.values(), norms)},
        cluster_count=int(count), eligible_queries=n, max_cluster=int(np.bincount(groups).max()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    idx, y, groups, missing, sources = collect()
    result, info = evaluate(idx, y, groups)
    result.to_csv(OUT / "contrasts.csv", index=False)
    info.update(published=110, included=len(idx), unavailable=missing,
                late_unique_numeric_profiles=int(np.unique(y.T,axis=0).shape[0]),
                max_published_error_day_and_all=max(v["max_abs_error_day_and_all"] for v in sources.values()),
                draws=DRAWS, seed=SEED, late_days=[3, 4],
                method="Equal weight per eligible query; paired cluster sums from day-specific repeat components. Gaussian multipliers shared by all included models and all three references. Two-sided simultaneous 95% max-|t| bands. Bonferroni-110 per reference; Bonferroni-330 protects all three.",
                limitations="D3/D4 informed model development, including unreported variants. These conditional intervals cover the listed comparisons under independent clusters. They cannot correct unknown adaptive search, a shift to test, or dependence across unlinked searches or across days. Two observed days are insufficient for a reliable interval over future days.")
    (OUT / "report.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(info, ensure_ascii=False))
    print(result[["model","reference","delta","max_t_joint_lo","max_t_joint_hi","max_t_joint_p","bonferroni_110_p"]].to_string(index=False))


if __name__ == "__main__":
    main()
