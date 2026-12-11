"""Evaluate frozen V59 affordable over matched V45 history/reporting scenarios."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import gc
import json
from pathlib import Path
import resource
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from v27 import uncertainty as u
from v30.fresh import signals
from v31 import intent
from v39 import rewrite
from v40 import stress as s40
from v45 import catalog
from v59 import rediscovery

OUT = ROOT / "results_v59/stress"
KEY = ["day", "query_index"]
MODELS = ["affordable", "catalog", "blend99"]


def original():
    def read(path, columns):
        return pd.read_csv(ROOT / path, usecols=KEY + columns, float_precision="round_trip")
    base = read("results_v45/catalog/per_query.csv.gz", ["catalog", "blend99", "pooled_odds"])
    new = read("results_v59/rediscovery/per_query.csv.gz", ["affordable"])
    groups = read("results_v21/audit/clusters.csv.gz", ["component"])
    base = base.merge(new, on=KEY, validate="one_to_one").merge(groups, on=KEY, validate="one_to_one")
    assert base.groupby("day").size().tolist() == [6577,6422,5958,5938,6397]
    return base


def adjustments(b, a, base):
    """Only current item-view flags in V40 implicit and V59 rediscovery are censored."""
    implicit, _ = s40.precompute(b, a, base)
    cat = catalog.variants(b, a, base)["catalog"]
    seen = a[:, 8] > 0
    hours = a[:, 10]
    scratch = a.copy()
    combined, counts = [], []
    for cut in s40.CUTS:
        scratch[:, 8] = a[:, 8]
        hidden = seen & (hours < cut)
        scratch[hidden, 8] = 0
        signal = rediscovery.signal(b, scratch)["affordable"]
        if cut == 0:
            signal0 = signal.copy()
        assert np.all(signal >= signal0)
        assert np.all((signal == signal0) | hidden)
        combined.append(cat + signal)
        counts.append(dict(hours=cut, hidden_views=int(hidden.sum()), receiving_bonus=int((signal > 0).sum()),
                           newly_receiving=int((signal > signal0).sum())))
    return implicit, cat, combined, counts


def matched(day, source, fractions, previous):
    b = u.Boundary(day, labels=True)
    unmasked22, features, names = u.make(b)
    coefs = json.loads((ROOT / f"results_v24/transport/day{day}.json").read_text())["tilted"]
    assert list(coefs) == ["gap", *names]
    residual = u.linear_predict(np.zeros_like(unmasked22), features, np.array(list(coefs.values())))
    del features
    gc.collect()
    a = u.array(b)
    base = b.predict(.25)[0]
    z = u.standardize_by_query(b.d.group, base)
    implicit, cat, combined, counts = adjustments(b, a, base)
    fresh = signals(a)["fresh"]
    offer = u.components(a, u.array(b, "offer_shape", "v2/cache"))
    bulk, revisit = offer["bulk"], offer["revisit"]
    del offer
    clock, (model, model_sha) = u.Clock(b, a), u.ckpt(day)
    route = np.load(ROOT / "results_v27/domain/train.npy", mmap_mode="r")[b.d.group] < 1
    metric = u.PreparedNDCG(b.d.group, b.d.item, b.d.y)
    good = metric.ideal > 0
    ids = metric.group_ids[good]
    archived = source.loc[source.day == day].set_index("query_index").loc[ids].reset_index()
    rank = lambda scores: metric.per_query(scores)[good]
    fixed = rank(b.blend99)
    np.testing.assert_array_equal(fixed, archived.blend99)
    np.testing.assert_array_equal(route[metric.starts][good], archived.pooled_odds < 1)
    accum = np.zeros((len(fixed),len(fractions),2))
    reps = []
    for rep in range(-1, u.SPEC["seeds"]):
        full = rep < 0
        seed = u.SPEC["seed"] + 113 * day + max(rep, 0)
        keep = np.random.default_rng(seed).random(len(b.starts)) < (1. if full else .42)
        prev, valid, lag = u.prior_rows(clock, keep)
        inp = u.network_features(b, a, prev, valid, lag, base, z)
        neural, _ = u.neural_predict(inp, model)
        if full:
            np.testing.assert_array_equal(neural, np.load(ROOT / f"results_v22/neural/pred_day{day}.npy", mmap_mode="r"))
            np.testing.assert_array_equal(unmasked22, inp.v21 + bulk + revisit)
        v30 = np.where(route, inp.v21+bulk+revisit+residual, neural+bulk+revisit)+fresh
        def cached(bb, aa):
            assert bb is b and aa is a
            return prev, valid.copy(), lag
        with patch.object(intent, "previous", side_effect=cached), patch.object(rewrite, "previous", side_effect=cached):
            v39 = v30 + rewrite.variants(b, a, v30)["retain"]
        this = np.empty_like(accum)
        for k in range(1 if full else len(fractions)):
            v40 = v39 + implicit[k]
            this[:, k, 0] = rank(v40 + combined[k])
            this[:, k, 1] = rank(v40 + cat)
        if full:
            np.testing.assert_allclose(this[:, 0, :], archived[["affordable", "catalog"]], rtol=0, atol=2e-15)
            max_error = abs(this[:, 0, :] - archived[["affordable","catalog"]].to_numpy()).max(axis=0).tolist()
        else:
            accum += this
            mix = np.einsum("qkm,k->qm", this, fractions)
            reps.append(dict(day=day, seed=seed, replicate=rep, fraction=float(keep.mean()),
                             vs_v45=float((mix[:, 0]-mix[:, 1]).mean()), vs_991=float((mix[:, 0]-fixed).mean())))
    accum /= u.SPEC["seeds"]
    mix = np.einsum("qkm,k->qm", accum, fractions)
    frames = {}
    for key, frame in [(str(c),accum[:,k,:]) for k,c in enumerate(s40.CUTS)]+[("test_mix",mix)]:
        f = archived.drop(columns=["catalog","affordable"]).copy()
        f["affordable"], f["catalog"] = frame[:, 0], frame[:, 1]
        np.testing.assert_allclose(f.catalog.mean(), previous["report"][key][f"day{day}"]["ndcg"]["v45_catalog"], rtol=0, atol=2e-15)
        frames[key] = f
    print("day",day,"replicated",len(fixed),"original errors",max_error,"mixed vs V45",np.mean(mix[:,0]-mix[:,1]),flush=True)
    return frames, counts, reps, dict(max_error_affordable_v45=max_error, model_sha=model_sha,
                                     past_training_dates=rediscovery.SPEC["schedule"][str(day)])


def compare(frame, scenario, period):
    weights = frame.pooled_odds.clip(.2,5).to_numpy()
    groups = pd.MultiIndex.from_frame(frame[["day", "component"]])
    rows = []
    for ref in ("catalog", "blend99"):
        diff = (frame.affordable - frame[ref]).to_numpy()
        raw = u.ci(diff, np.ones(len(diff)), groups)
        wg = u.ci(diff, weights, groups)
        rows.append(dict(scenario=scenario,period=period,ref=ref,n=len(frame),clusters=raw["clusters"],
                         ndcg=frame.affordable.mean(),reference=frame[ref].mean(),delta=raw["mean"],
                         low95=raw["ci95"][0],high95=raw["ci95"][1], weighted_delta=wg["mean"],
                         weighted_low95=wg["ci95"][0],weighted_high95=wg["ci95"][1],
                         wins=int((diff>1e-14).sum()),losses=int((diff< -1e-14).sum())))
    return rows


def adjustment():
    """Sensitivity to inspecting the published models, for each reported window/scenario."""
    from scipy.stats import t
    table = pd.read_csv(OUT / "summary.csv")
    catalog = pd.read_csv(ROOT / "results_v59/comparison.csv", sep=";", usecols=["Раунд", "Кандидат"])
    assert len(catalog)==153 and catalog.iloc[-1]["Раунд"]=="V59"
    catalog_size=len(catalog)
    subset=table[table.scenario.isin(["full","test_mix"]) & table.period.isin(["all","late"])]
    rows=[]
    for r in subset.itertuples():
        df=r.clusters-1
        se=(r.high95-r.low95)/(2*t.ppf(.975,df))
        weighted_se=(r.weighted_high95-r.weighted_low95)/(2*t.ppf(.975,df))
        for m in (catalog_size,2*catalog_size):
            c=t.ppf(1-.025/m,df)
            rows.append(dict(period=r.period,scenario=r.scenario,reference=r.ref,
                published_models=catalog_size,tests=m,delta=r.delta,lo=r.delta-c*se,hi=r.delta+c*se,
                adjusted_p=min(1.,m*2*t.sf(abs(r.delta/se),df)),
                weighted_delta=r.weighted_delta, weighted_lo=r.weighted_delta-c*weighted_se,
                weighted_hi=r.weighted_delta+c*weighted_se))
    pd.DataFrame(rows).to_csv(OUT/"published_adjustment.csv",index=False,float_format="%.17g")

def main():
    for path in (catalog.OUT/"train.npy",rediscovery.REACH/"train.npy",intent.OUT/"train_modifiers.npy",intent.OUT/"train_query.npy"):
        if not path.exists():
            raise FileNotFoundError(path)
    OUT.mkdir(parents=True, exist_ok=True)
    original_data = original()
    previous = json.loads((ROOT/"results_v45/stress/report.json").read_text())
    fractions = np.asarray(previous["test_day_weights"])
    np.testing.assert_array_equal(previous["cutoffs_hours"], s40.CUTS)
    archive, counts, reps, checks = {}, {}, [], {}
    for day in (3,4):
        assert all(value < day for value in rediscovery.SPEC["schedule"][str(day)])
        archive[day], counts[str(day)], sub, checks[str(day)] = matched(day, original_data, fractions, previous)
        reps.extend(sub)
        gc.collect()
    rows = []
    for period, frame in ([("all",original_data), ("late",original_data[original_data.day>=3])] +
                          [(f"day{d}",original_data[original_data.day==d]) for d in range(5)]):
        rows.extend(compare(frame,"full",period))
    for scenario in archive[3]:
        for period, frame in (("day3",archive[3][scenario]),("day4",archive[4][scenario]),
                              ("late",pd.concat([archive[3][scenario],archive[4][scenario]]))):
            rows.extend(compare(frame,scenario,period))
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"summary.csv",index=False,float_format="%.17g")
    pd.DataFrame(reps).to_csv(OUT/"replicate_summaries.csv",index=False,float_format="%.17g")
    out=dict(results=rows,retention=.42,masks_per_day=u.SPEC["seeds"],seed_base=u.SPEC["seed"],
             cutoffs=s40.CUTS,fractions=fractions.tolist(),test_query_counts=previous["test_day_counts"],
             verification=checks,evidence=counts,reach_train_sha256=u.sha(rediscovery.REACH/"train.npy"),
             method="Retain all evaluated queries. V45 and V59 share each random prior-search mask used in V45 stress. The V45 catalogue rule uses its original modifiers. For V59 only the prior-training-days listing/location snapshot stays fixed (D0–2 for both late days). Remove item-view evidence newer than the same cutoff in both V40 and V59 branches; in V59 an item can newly qualify as unseen. Per-query average of 12 masks and 5 test-day-weighted cutoffs before the paired cluster-t intervals; day-specific components and clipped V11 odds [0.2,5].",
             limitations="Sensitivity model, actual hidden views cannot be recovered. D3/D4 were repeatedly inspected; affordable is a diagnostic variant of the prespecified available rule. Reported intervals are pointwise for the fixed rule and ignore model selection and calendar-day drift.",
             peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (OUT/"report.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(table.loc[(table.scenario.isin(["full","test_mix"])) & (table.period.isin(["all","late","day3","day4"]))].to_string(index=False),flush=True)


if __name__=="__main__":
    if "--adjust-only" not in sys.argv:
        main()
    adjustment()
