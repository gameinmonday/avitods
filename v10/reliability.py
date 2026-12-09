"""Reweight the seven V2 models using their local agreement in each search."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, group_starts, paired_delta, standardize_by_query
from v8.data import BASE, load_split
from v9.pctr_gate import references

OUT = ROOT / "results_v10/reliability"
STRONG = (0.25, 0.60)
TOL = 1e-14


def rank_head(group, item, scores, width):
    starts = group_starts(group)
    position = np.arange(len(group)) - np.repeat(starts, np.diff(np.r_[starts, len(group)]))
    order = np.lexsort((item, -scores, group))
    head = np.empty(len(group), dtype=bool)
    head[order] = position < width
    return starts, head


def calculate(split, tiny, strengths):
    base_z = standardize_by_query(split.group, split.baseline)
    old = standardize_by_query(split.group, split.incumbent)
    tiny_z = standardize_by_query(split.group, tiny)
    anchor = 0.99*old + 0.01*tiny_z
    starts, head = rank_head(split.group, split.item, anchor, width=12)
    sizes = np.diff(np.r_[starts, len(split.group)])
    counts = np.add.reduceat(head.astype(np.int32), starts)
    v2_scores = split.z[:, :len(BASE)]
    # Eight pseudo-observations with residual squared distance one keep the
    # adjustment modest when only a few candidates are present.
    distance = np.add.reduceat(np.where(head[:, None], (v2_scores - base_z[:, None])**2, 0), starts, axis=0)
    distance = (distance + 8) / (counts[:, None] + 8)
    weights = split.v2_weights[split.config[starts]]
    mix_share = split.share[split.config]
    scores = {0.: anchor}
    for strength in strengths:
        if strength == 0:
            continue
        adjusted = weights / (1 + strength*distance)
        adjusted /= np.sum(adjusted, axis=1, keepdims=True)
        changed = np.einsum("ij,ij->i", v2_scores, np.repeat(adjusted, sizes, axis=0))
        v3 = (1-mix_share)*standardize_by_query(split.group, changed) + mix_share*split.z[:, -1]
        scores[strength] = .99*standardize_by_query(split.group, v3) + .01*tiny_z
    return scores


def score_day(day, strengths, ref):
    split = load_split(day, labels=True)
    _, _, _, _, tiny, _, _ = references(day)
    versions = calculate(split, tiny, strengths)
    metric = PreparedNDCG(split.group, split.item, split.y)
    good = metric.ideal > 0
    qid = metric.group_ids[good]
    v3 = metric.per_query(split.incumbent)[good]
    vals = {strength: metric.per_query(value)[good] for strength,value in versions.items()}
    fold = split.fold[metric.starts][good]
    expected = ref.loc[ref.day==day].set_index("query_index").loc[qid]
    np.testing.assert_allclose(vals[0.],expected.blend_1pct,atol=1e-14,rtol=0)
    np.testing.assert_allclose(v3,expected.v3,atol=1e-14,rtol=0)
    return vals, v3, fold, qid


def report(samples, current, clean):
    return {"eligible":len(samples),"candidate":float(samples.mean()),"blend99":float(current.mean()),
            "v3":float(clean.mean()),"vs_blend99":paired_delta(samples,current),"vs_v3":paired_delta(samples,clean)}


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    ref = pd.read_csv(ROOT/"results_all_days/per_query.csv.gz",
                      usecols=["query_index","day","v3","blend_1pct"])
    history = [score_day(d,STRONG,ref) for d in range(3)]
    def summarize(strength,days):
        sub = [(xx[strength],xx[0.],z) for xx,z,_,_ in days]
        return report(*(np.concatenate(x) for x in zip(*sub)))
    early = {s:summarize(s,history) for s in STRONG}
    wins = {s:sum(float((v[s]-v[0.]).mean())>TOL for v,*_ in history) for s in STRONG}
    options = sorted(STRONG,key=lambda s:(-early[s]["vs_blend99"]["mean"],s))
    best = options[0]
    selected_by_early = next((s for s in options if early[s]["vs_blend99"]["mean"]>TOL and wins[s]>=2),best)
    d3 = score_day(3,[selected_by_early],ref)
    vals, _, fold, _ = d3
    diff = vals[selected_by_early]-vals[0.]
    fold_wins = sum(float(diff[fold==f].mean())>TOL for f in np.unique(fold))
    accepted_d3 = early[selected_by_early]["vs_blend99"]["mean"]>TOL and wins[selected_by_early]>=2 and float(diff.mean())>TOL and fold_wins>=3
    locked = OUT/"choice.json"
    locked.write_text(json.dumps({"strength":selected_by_early,"diagnostic_only":not accepted_d3,
                                  "early":early,"day3_wins":int(fold_wins)},indent=2))
    days = history+[d3,score_day(4,[selected_by_early],ref)]
    summary = {"choice_sha":hashlib.sha256(locked.read_bytes()).hexdigest(),
               "days":[summarize(selected_by_early,[d]) for d in days],
               "all":summarize(selected_by_early,days),"days1_4":summarize(selected_by_early,days[1:])}
    (OUT/"report.json").write_text(json.dumps(summary,indent=2))
    pd.concat([pd.DataFrame({"day":day,"query_index":ids,"candidate":s[selected_by_early]})
               for day,(s,_,_,ids) in enumerate(days)]).to_csv(OUT/"per_query.csv.gz",index=False,float_format="%.17g")
    print(json.dumps({"strength":selected_by_early,"passed":accepted_d3,
                      "deltas":[r["vs_blend99"]["mean"] for r in summary["days"]],
                      "all":summary["all"]["vs_blend99"]},indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--test-output",type=Path)
    args = cli.parse_args()
    if args.test_output:
        strength = json.loads((OUT/"choice.json").read_text())["strength"]
        tiny = np.load(ROOT/"v6/tiny/pred_test.npy",mmap_mode="r")
        np.save(args.test_output,calculate(load_split("test"),tiny,[strength])[strength])
    else:
        run()
