"""Fixed V67 vote changes on identically stressed V59, V45 and 99/1 baselines."""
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

from v59 import stress as parent_stress
from v67 import vote

OUT=ROOT / "results_v67/stress"
KEY=["day","query_index"]
MODELS=("mean_cutoff","majority")
REFERENCES=("affordable","catalog","blend99")
PUBLISHED=199

def original():
    frames=parent_stress.original()
    scored=pd.read_csv(vote.OUT/"per_query.csv.gz", usecols=KEY+list(MODELS), float_precision="round_trip")
    both=frames.merge(scored,on=KEY,validate="one_to_one")
    assert len(both)==len(frames)
    return both

def cutoff_deltas(b,base):
    heads=[vote.probabilities(b.d)]
    for seed in vote.SEEDS:
        heads.append(np.load(vote.OUT/f"seed{seed}/train.npy",mmap_mode="r")[b.d.rows])
    np.testing.assert_array_equal(vote.swap(b,b.v12,[heads[0]],1),base)
    return (vote.swap(b,b.v12,[np.mean(heads,axis=0)],1)-base,
            vote.swap(b,b.v12,heads,2)-base)

def adjustments(b, a, base):
    """Only current item-view flags in V40 implicit and V59 rediscovery are censored."""
    implicit, _ = s40.precompute(b, a, base)
    cat = catalog.variants(b, a, base)["catalog"]
    seen = a[:, 8] > 0
    hours = a[:, 10]
    scratch = a.copy()
    updates, counts = [], []
    for cut in s40.CUTS:
        scratch[:, 8] = a[:, 8]
        hidden = seen & (hours < cut)
        scratch[hidden, 8] = 0
        signal = rediscovery.signal(b, scratch)["affordable"]
        if cut == 0:
            signal0 = signal.copy()
        assert np.all(signal >= signal0)
        assert np.all((signal == signal0) | hidden)
        updates.append(signal)
        counts.append(dict(hours=cut, hidden_views=int(hidden.sum()), receiving_bonus=int((signal > 0).sum()),
                           newly_receiving=int((signal > signal0).sum())))
    return implicit, cat, updates, counts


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
    changes = cutoff_deltas(b,base)
    z = u.standardize_by_query(b.d.group, base)
    implicit, cat, affordable, counts = adjustments(b, a, base)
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
    score_names = [*MODELS, "affordable", "catalog"]
    accum = np.zeros((len(fixed),len(fractions),len(score_names)))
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
            v45 = v40 + cat
            anchor = v45 + affordable[k]
            # Preserve the original operation order for each released branch.
            for j,change in enumerate(changes):
                this[:,k,j] = rank(anchor + change)
            this[:,k,2] = rank(v40 + (cat + affordable[k]))
            this[:,k,3] = rank(v45)
        if full:
            np.testing.assert_allclose(this[:, 0, :], archived[score_names], rtol=0, atol=2e-15)
            max_error = abs(this[:, 0, :] - archived[score_names].to_numpy()).max(axis=0).tolist()
        else:
            accum += this
            mix = np.einsum("qkm,k->qm", this, fractions)
            reps.append(dict(day=day, seed=seed, replicate=rep, fraction=float(keep.mean()),
                             **{name+"_vs_v59":float((mix[:,j]-mix[:,2]).mean()) for j,name in enumerate(MODELS)}))
    accum /= u.SPEC["seeds"]
    mix = np.einsum("qkm,k->qm", accum, fractions)
    frames = {}
    for key, frame in [(str(c),accum[:,k,:]) for k,c in enumerate(s40.CUTS)]+[("test_mix",mix)]:
        f=archived.copy()
        f[score_names]=frame
        old=previous.loc[(previous.scenario==key)&(previous.period==f"day{day}")&(previous.ref=="catalog")].iloc[0]
        np.testing.assert_allclose([f.affordable.mean(),f.catalog.mean()],[old.ndcg,old.reference],rtol=0,atol=2e-15)
        frames[key] = f
    print("day",day,"replicated",len(fixed),"original errors",max_error,"mixed vs V59",(mix[:,:2]-mix[:,[2]]).mean(axis=0),flush=True)
    return frames, counts, reps, dict(unmasked_query_max_abs_error=dict(zip(score_names,max_error)), model_sha=model_sha,
                                     past_training_dates=rediscovery.SPEC["schedule"][str(day)])


def compare(frame,scenario,period,models=MODELS,references=REFERENCES):
    weights=frame.pooled_odds.clip(.2,5).to_numpy()
    cluster=pd.MultiIndex.from_frame(frame[["day","component"]])
    rows=[]
    for name in models:
        for ref in references:
            diff=(frame[name]-frame[ref]).to_numpy()
            raw=u.ci(diff,np.ones(len(frame)),cluster)
            weighted=u.ci(diff,weights,cluster)
            rows.append(dict(scenario=scenario,period=period,model=name,ref=ref,n=len(frame),clusters=raw["clusters"],
                ndcg=frame[name].mean(),reference=frame[ref].mean(),delta=raw["mean"],
                low95=raw["ci95"][0],high95=raw["ci95"][1],weighted_delta=weighted["mean"],
                weighted_low95=weighted["ci95"][0],weighted_high95=weighted["ci95"][1],
                wins=int((diff>1e-14).sum()),losses=int((diff< -1e-14).sum())))
    return rows

def adjustment(table):
    from scipy.stats import t
    subset=table[table.scenario.isin(["full","test_mix"]) & table.period.isin(["all","late"])]
    rows=[]
    for r in subset.itertuples():
        df=r.clusters-1
        quantile=t.ppf(.975,df)
        se=(r.high95-r.low95)/(2*quantile)
        weighted_se=(r.weighted_high95-r.weighted_low95)/(2*quantile)
        for m in (PUBLISHED,len(REFERENCES)*PUBLISHED):
            c=t.ppf(1-.025/m,df)
            rows.append(dict(period=r.period,scenario=r.scenario,model=r.model,reference=r.ref,
                eligible=r.n,clusters=r.clusters,models=PUBLISHED,tests=m,delta=r.delta,lo=r.delta-c*se,hi=r.delta+c*se,
                adjusted_p=min(1.,m*2*t.sf(abs(r.delta/se),df)),weighted_delta=r.weighted_delta,
                weighted_lo=r.weighted_delta-c*weighted_se,weighted_hi=r.weighted_delta+c*weighted_se,
                weighted_adjusted_p=min(1.,m*2*t.sf(abs(r.weighted_delta/weighted_se),df))))
    pd.DataFrame(rows).to_csv(OUT/"published_adjustment.csv",index=False,float_format="%.17g")

def main():
    for path in (catalog.OUT/"train.npy",rediscovery.REACH/"train.npy",intent.OUT/"train_modifiers.npy",intent.OUT/"train_query.npy"):
        if not path.exists():
            raise FileNotFoundError(path)
    OUT.mkdir(parents=True, exist_ok=True)
    published=pd.read_csv(ROOT/"results_v68/comparison.csv",sep=";",usecols=["Раунд"])
    assert [int((published["Раунд"]==r).sum()) for r in ("V67","V68")] == [6,8]
    assert len(published) == PUBLISHED
    original_data = original()
    previous=pd.read_csv(parent_stress.OUT/"summary.csv",float_precision="round_trip")
    audit=json.loads((parent_stress.OUT/"report.json").read_text())
    fractions=np.asarray(audit["fractions"])
    np.testing.assert_array_equal(audit["cutoffs"],s40.CUTS)
    archive, counts, reps, checks = {}, {}, [], {}
    for day in (3,4):
        assert all(value < day for value in rediscovery.SPEC["schedule"][str(day)])
        archive[day], counts[str(day)], sub, checks[str(day)] = matched(day, original_data, fractions, previous)
        reps.extend(sub)
        gc.collect()
    rows,direct = [],[]
    for period, frame in ([("all",original_data), ("late",original_data[original_data.day>=3])] +
                          [(f"day{d}",original_data[original_data.day==d]) for d in range(5)]):
        rows.extend(compare(frame,"full",period))
        direct.extend(compare(frame,"full",period,["mean_cutoff"],["majority"]))
    for scenario in archive[3]:
        for period, frame in (("day3",archive[3][scenario]),("day4",archive[4][scenario]),
                              ("late",pd.concat([archive[3][scenario],archive[4][scenario]]))):
            rows.extend(compare(frame,scenario,period))
            direct.extend(compare(frame,scenario,period,["mean_cutoff"],["majority"]))
    pd.DataFrame(direct).to_csv(OUT/"direct_two_variants.csv",index=False,float_format="%.17g")
    table = pd.DataFrame(rows)
    adjustment(table)
    table.to_csv(OUT/"summary.csv",index=False,float_format="%.17g")
    pd.DataFrame(reps).to_csv(OUT/"replicate_summaries.csv",index=False,float_format="%.17g")
    out=dict(results=rows,published_variants=PUBLISHED,bonferroni_by_reference=PUBLISHED,bonferroni_all_three_references=PUBLISHED*3,seed_models=vote.SEEDS,retention=.42,masks_per_day=u.SPEC["seeds"],seed_base=u.SPEC["seed"],
             cutoffs=s40.CUTS,fractions=fractions.tolist(),test_query_counts=audit["test_query_counts"],
             verification=checks,evidence=counts,reach_train_sha256=u.sha(rediscovery.REACH/"train.npy"),
             method="V67 freezes the entire stressed V59 pipeline and adds the score difference of the fixed V15 cutoff intervention (mean_cutoff or majority) versus the original V15. The extra models are loaded from precomputed chronological query-held-out predictions. Retain all evaluated queries. V45 and V59 share each random prior-search mask used in V45 stress. The V45 catalogue rule uses its original modifiers. For V59 only the prior-training-days listing/location snapshot stays fixed (D0–2 for both late days). Remove item-view evidence newer than the same cutoff in both V40 and V59 branches; in V59 an item can newly qualify as unseen. Per-query average of 12 masks and 5 test-day-weighted cutoffs before the paired cluster-t intervals; day-specific components and clipped V11 odds [0.2,5].",
             limitations="Sensitivity model, actual hidden views cannot be recovered. D3/D4 were repeatedly inspected; mean_cutoff is a diagnostic variant and majority the prespecified primary. Pointwise intervals describe the fixed historical comparisons. Bonferroni intervals cover 199 published candidate choices for a fixed reference and 597 comparisons across three references within one scenario/period. These corrections cannot repair adaptive feature development or estimate calendar-day drift.",
             peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (OUT/"report.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(table.loc[(table.scenario.isin(["full","test_mix"])) & (table.period.isin(["all","late","day3","day4"]))].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
