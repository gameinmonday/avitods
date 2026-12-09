"""One fixed tiny expected-NDCG utility with item-specific random ideal denominators."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, group_starts, paired_delta, standardize_by_query
from v10.tiny_contacts import Features

OUT = ROOT / "results_v10/expected_ndcg"
RECIPE = {"component": "Pinned tiny P0, P1 (open only), P3 (contact); no model fitting.",
          "hypothesis": "Rank by expected item gain divided by ideal DCG for the same query. Conditioning on an item contact typically increases IDCG more than conditioning on an open.",
          "other_actions": "Independent Poisson(mean=sum of other p1), Poisson(mean=sum of other p3); means exclude the item being scored.",
          "expectation": "For each own outcome y=1,3 sum the reciprocal conditional IDCG using 0..9 Poisson masses and full >=10 tail on both axes. utility=p1*E1+3*p3*E3. No interpolation or learned coefficients.",
          "blend": "99% within-query z(V3) and 1% within-query z(utility)",
          "export": "Positive versus 99/1 on both day 3 and day 4, over pooled eligible searches, and on at least 3/5 individual days; also positive versus V3 on day 4."}


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def inverse_ideal(own):
    # Coordinates are (#other opens, #other contacts), both capped at ten.
    opens, contacts = np.ogrid[0:11, 0:11]
    discount = np.r_[0., np.cumsum(1/np.log2(np.arange(2, 12)))]
    npos = np.minimum(opens + contacts + 1, 10)
    ncontact = np.minimum(contacts + int(own == 3), 10)
    return 1. / (discount[npos] + 2 * discount[ncontact])


def poisson_masses(rate):
    mass = np.empty((len(rate), 11), dtype=np.float64)
    mass[:, 0] = np.exp(-rate)
    for k in range(1, 10):
        mass[:, k] = mass[:, k-1] * rate / k
    mass[:, 10] = np.maximum(0., 1. - mass[:, :10].sum(axis=1))
    return mass


def utility(group, p1, p3):
    p1, p3 = np.asarray(p1, float), np.asarray(p3, float)
    starts = group_starts(group)
    sizes = np.diff(np.r_[starts, len(group)])
    def other(p):
        return np.maximum(np.repeat(np.add.reduceat(p, starts), sizes) - p, 0.)
    rate1, rate3 = other(p1), other(p3)
    kernels = [inverse_ideal(1), inverse_ideal(3)]
    out = np.empty_like(p1)
    ratio = np.empty_like(p1)
    for offset in range(0, len(group), 32768):
        block = slice(offset, offset+32768)
        mass1, mass3 = poisson_masses(rate1[block]), poisson_masses(rate3[block])
        e1, e3 = (np.einsum('ij,ij->i', mass1 @ k, mass3) for k in kernels)
        out[block] = p1[block] * e1 + 3. * p3[block] * e3
        ratio[block] = 3. * e3 / e1
    if not np.isfinite(out).all() or np.min(ratio) < 1.-1e-12 or np.max(ratio) > 3.+1e-12:
        raise ValueError("Invalid conditional expected gain")
    return out, {"effective_contact_ratio_p05_median_p95": np.quantile(ratio, [.05,.5,.95]).tolist(),
                 "median_other_expected_opens": float(np.median(rate1)),
                 "median_other_expected_contacts": float(np.median(rate3))}


def self_check():
    # With no other listing, any positive item yields NDCG 1 regardless of gain.
    s, _ = utility(np.arange(3), np.array([0., .2, .4]), np.array([.5, .2, .1]))
    np.testing.assert_allclose(s, [.5, .4, .5], atol=1e-15, rtol=0.)
    from scipy.stats import poisson
    rates = np.array([0., 1e-5, .1, 2., 11., 93.])
    np.testing.assert_allclose(poisson_masses(rates)[:, 10], poisson.sf(9, rates), atol=1e-14, rtol=0.)
    # Independently enumerate unsaturated counts and direct sorted true gains.
    po = np.array([.05, .2, .28]); pc = np.array([.03, .17, .01]); expected = []
    for j in range(3):
        others = np.arange(3) != j
        rates = [po[others].sum(), pc[others].sum()]
        a, b = [poisson.pmf(np.arange(21), v) for v in rates]
        value = 0.
        for n in range(21):
            for m in range(21):
                for gain, prob in [(1, po[j]), (3, pc[j])]:
                    labels = sorted(([gain] + [1]*n + [3]*m), reverse=True)[:10]
                    ideal = sum(y / np.log2(i+2) for i, y in enumerate(labels))
                    value += prob * gain / ideal * a[n] * b[m]
        expected.append(value)
    scores, _ = utility(np.zeros(3), po, pc)
    np.testing.assert_allclose(scores, expected, atol=1e-14, rtol=0.)


def summary(table):
    return {"n": len(table), **{name: float(table[name].mean()) for name in ("v3", "fixed01", "expected_ndcg")},
            **{f"vs_{name}": paired_delta(table.expected_ndcg, table[name]) for name in ("v3", "fixed01")},
            "up_vs_fixed01": int((table.expected_ndcg > table.fixed01).sum()),
            "down_vs_fixed01": int((table.expected_ndcg < table.fixed01).sum())}


def scores(features):
    u, details = utility(features.d.group, features.p1, features.p3)
    return .99 * features.v3 + .01 * standardize_by_query(features.d.group, u), details


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    design = OUT/"design.json"
    if design.exists() and json.loads(design.read_text()) != RECIPE:
        raise ValueError("Frozen design mismatch")
    write(design, RECIPE)
    self_check()
    reference = pd.read_csv(ROOT/"results_all_days/per_query.csv.gz", dtype={"search_id": str},
                            usecols=["day", "query_index", "search_id", "v3", "blend_1pct"],
                            float_precision="round_trip").set_index("query_index", verify_integrity=True)
    frames = []; days = {}; diagnostics = {}
    for d in range(5):
        features = Features(d, labels=True)
        split = features.d
        metric = PreparedNDCG(split.group, split.item, split.y)
        key = metric.group_ids[metric.ideal > 0]
        aligned = reference.loc[key]
        np.testing.assert_array_equal(aligned.day, np.full(len(key), d))
        def measure(score):
            return metric.per_query(score)[metric.ideal > 0]
        fixed = measure(features.leader)
        # Original V3 scores are retained for ties in the published comparison.
        v3 = measure(split.incumbent)
        np.testing.assert_allclose(v3, aligned.v3, atol=2e-15, rtol=0.)
        np.testing.assert_allclose(fixed, aligned.blend_1pct, atol=2e-15, rtol=0.)
        final, diagnostics[str(d)] = scores(features)
        result = pd.DataFrame({"day": d, "query_index": key, "search_id": aligned.search_id.to_numpy(),
                               "v3": v3, "fixed01": fixed, "expected_ndcg": measure(final)})
        frames.append(result); days[str(d)] = summary(result)
        del features, split, metric, final; gc.collect()
    frame = pd.concat(frames, ignore_index=True)
    np.testing.assert_array_equal(sorted(frame.search_id), sorted(reference.search_id))
    pooled = summary(frame)
    forward = summary(frame.loc[frame.day > 0])
    passed = (all(days[str(d)]["vs_fixed01"]["mean"] > 0 for d in (3,4)) and pooled["vs_fixed01"]["mean"] > 0
              and sum(v["vs_fixed01"]["mean"] > 0 for v in days.values()) >= 3 and days["4"]["vs_v3"]["mean"] > 0)
    out = {"design_sha256": hashlib.sha256(design.read_bytes()).hexdigest(), "days": days, "all": pooled,
           "days1_4": forward, "diagnostics": diagnostics, "export_passed": bool(passed)}
    frame.to_csv(OUT/"per_query.csv.gz", index=False, float_format="%.17g")
    write(OUT/"evaluation.json", out)
    print(json.dumps({"daily_vs_fixed01": [v["vs_fixed01"]["mean"] for v in days.values()],
                      "day4": days["4"], "all": pooled, "export_passed": passed}, indent=2))


def export():
    report = json.loads((OUT/"evaluation.json").read_text())
    if not report["export_passed"] or report["design_sha256"] != hashlib.sha256((OUT/"design.json").read_bytes()).hexdigest():
        raise ValueError("The frozen independent export criterion must pass")
    score, _ = scores(Features("test", labels=False))
    np.save(OUT/"pred_test.npy", score, allow_pickle=False)


def pack():
    from v8.pack_candidate import changed_sets, pack_candidate
    from v3.release import KEYS, TYPES, PackingReference, sha
    candidate = OUT / "pred_test.npy"
    report = pack_candidate(candidate, OUT)
    old_dir = ROOT / "results_v7/fixed01"
    old_file = old_dir / "submission-top10.txt"
    old_receipt = json.loads((old_dir / "verified.json").read_text())
    if sha(old_file) != old_receipt["packed_sha256"]:
        raise ValueError("Fixed01 file fingerprint differs from its release")
    test = pd.read_csv(ROOT / "data/test.csv.gz", usecols=KEYS, dtype=TYPES, keep_default_na=False)[KEYS]
    ref = PackingReference(test)
    old = ref.verify(old_file, Features("test", labels=False).leader)
    new = ref.verify(OUT / "submission-top10.txt", np.load(candidate, mmap_mode="r"))
    changes = old != new
    summary = {"test_rows": len(test), "test_queries": len(ref.sizes), "top_indices": len(new),
               "packed_bytes": report["packed_bytes"], "packed_sha256": report["packed_sha256"],
               "fixed01_packed_sha256": old_receipt["packed_sha256"],
               "top10_queries_with_reordered_or_replaced_item": int(np.logical_or.reduceat(changes, ref.top_starts).sum()),
               "top10_queries_with_set_change": changed_sets(old, new, ref.top_starts),
               "top1_queries_changed": int(changes[ref.top_starts].sum()),
               "top10_positions_changed": int(changes.sum())}
    write(OUT/"vs_fixed01_export.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["backtest", "export", "pack"])
    {"backtest": run, "export": export, "pack": pack}[parser.parse_args().stage]()
