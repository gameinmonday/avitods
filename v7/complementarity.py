"""Descriptive comparison of the fixed 95% V3 / 5% tiny mixture on day 3."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, paired_delta, standardize_by_query
from v3.common import Rows, d3_metric

WEIGHT = .05
TOLERANCE = 1e-12


def signs(delta):
    return np.where(delta > TOLERANCE, 1, np.where(delta < -TOLERANCE, -1, 0))


def main():
    rows = Rows("d3")
    complete, eligible, folds = d3_metric(rows)
    row_mask = np.repeat(eligible, complete.sizes)
    g = rows.group[row_mask]
    item = rows.item[row_mask]
    y = complete.y[row_mask]
    metric = PreparedNDCG(g, item, y)
    row_fold = np.repeat(folds, metric.sizes)
    matched_v3 = np.empty(len(g), dtype=np.float64)
    for k in range(5):
        old = np.load(ROOT / "v3/selection/shortlist" / f"inc_fold{k}.npy", mmap_mode="r")
        if old.shape != rows.group.shape:
            raise ValueError("Day-3 incumbent is misaligned.")
        matched_v3[row_fold == k] = old[row_mask][row_fold == k]
    tiny = rows.read_path("v6/tiny/pred_valid.npy")[row_mask]
    old_z = standardize_by_query(g, matched_v3)
    tiny_z = standardize_by_query(g, tiny)
    blend = (1-WEIGHT)*old_z + WEIGHT*tiny_z
    s0, s1, sb = [metric.per_query(s) for s in (matched_v3, tiny, blend)]

    # Check every matched incumbent against its published OOF query score.
    reference = pd.read_csv(ROOT / "v3/selection/shortlist/day3_oof.csv.gz")
    np.testing.assert_array_equal(reference.query_index, metric.group_ids)
    np.testing.assert_array_equal(reference.fold, folds)
    np.testing.assert_allclose(s0, reference.candidate, atol=2e-15, rtol=0)
    d_tiny = signs(s1-s0)
    d_blend = signs(sb-s0)

    correlations, overlaps = [], []
    same_winner = mix_same_winner = mix_same_set = mix_same_order = 0
    examples = {}
    for qi, (start, size) in enumerate(zip(metric.starts, metric.sizes)):
        sl = slice(start, start+size)
        kk = min(size, 10)
        # Within-query numeric ID is the original lexical tie-breaking order.
        old = np.lexsort((item[sl], -matched_v3[sl]))
        new = np.lexsort((item[sl], -tiny[sl]))
        mix = np.lexsort((item[sl], -blend[sl]))
        same_winner += old[0] == new[0]
        mix_same_winner += old[0] == mix[0]
        mix_same_set += set(old[:kk]) == set(mix[:kk])
        mix_same_order += np.array_equal(old[:kk], mix[:kk])
        overlaps.append(len(set(old[:kk]).intersection(new[:kk])) / kk)
        a = rankdata(matched_v3[sl])
        b = rankdata(tiny[sl])
        a -= a.mean()
        b -= b.mean()
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom > 0:
            correlations.append(float(np.dot(a, b) / denom))

        if d_blend[qi] <= 0:
            continue
        # First illustrative search in canonical order with exactly one adjacent
        # swap affecting top-10. Prefer a contact; use a card opening as fallback.
        length = min(size, 11)
        diff = np.flatnonzero(old[:length] != mix[:length])
        if len(diff)!=2 or diff[1] != diff[0]+1:
            continue
        p = int(diff[0])
        if old[p] != mix[p+1] or old[p+1] != mix[p]:
            continue
        rise, fall = old[p+1], old[p]
        yt = y[sl]
        if yt[rise] <= yt[fall]:
            continue
        priority = (int(yt[rise]==3), int(p==9))
        if priority in examples:
            continue
        def describe(idx):
            return {
                "item_lexical_ordinal": int(item[sl][idx])+1,
                "target": int(yt[idx]),
                "v3_rank": int(np.flatnonzero(old==idx)[0])+1,
                "tiny_rank": int(np.flatnonzero(new==idx)[0])+1,
                "blend_rank": int(np.flatnonzero(mix==idx)[0])+1,
                "v3_standardized_score": float(old_z[sl][idx]),
                "tiny_standardized_score": float(tiny_z[sl][idx]),
                "blend_score": float(blend[sl][idx]),
            }
        examples[priority] = {
            "day3_eligible_query_ordinal": qi+1,
            "query_index": int(metric.group_ids[qi]),
            "fold": int(folds[qi]),
            "candidates": int(size),
            "raised": describe(rise),
            "lowered": describe(fall),
            "ndcg": {"v3":float(s0[qi]), "tiny":float(s1[qi]), "blend":float(sb[qi])},
        }

    labels = [(-1,"worse"),(0,"unchanged"),(1,"better")]
    tab = {r:{c:int(np.sum((d_tiny==i)&(d_blend==j))) for j,c in labels} for i,r in labels}
    n = len(s0)
    report = {
        "day":3, "eligible_searches":n, "eligible_candidates":len(y),
        "tiny_weight":WEIGHT, "v3_weight":1-WEIGHT,
        "protocol":"Five matched day-3 folds; each query uses its held-out V3 incumbent, the fixed tiny checkpoint trained on days 0–2, and within-query separately standardized scores. All counts concern eligible searches.",
        "tie_order":"Lexical item_id, as in the contest. Spearman uses average ranks for tied scores and excludes constant rankings.",
        "sign_tolerance":TOLERANCE,
        "ndcg":{"v3":float(s0.mean()),"tiny":float(s1.mean()),"blend":float(sb.mean())},
        "paired_delta_blend_vs_v3":paired_delta(sb,s0),
        "top1_v3_tiny_agreement":{"queries":int(same_winner),"fraction":same_winner/n},
        "top10_v3_tiny_mean_overlap_fraction":float(np.mean(overlaps)),
        "within_query_v3_tiny_spearman":{"defined_queries":len(correlations),
                        "median":float(np.median(correlations)),"mean":float(np.mean(correlations))},
        "blend_vs_v3_changed_top1_queries":int(n-mix_same_winner),
        "blend_vs_v3_changed_top10_set_queries":int(n-mix_same_set),
        "blend_vs_v3_changed_top10_order_or_set_queries":int(n-mix_same_order),
        "blend_vs_v3_ndcg_counts":{name:int(np.sum(d_blend==j)) for j,name in labels},
        "tiny_vs_v3_ndcg_counts":{name:int(np.sum(d_tiny==j)) for j,name in labels},
        "cross_tab_rows_tiny_vs_v3_columns_blend_vs_v3":tab,
        "example_selection":"First canonical-order eligible query with a single adjacent promotion in the top eleven that improves NDCG. Prefer a promoted contact, then a crossing at the cutoff.",
        "example":examples[max(examples)] if examples else None,
    }
    path = Path(__file__).with_suffix(".json")
    path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
