"""Paired stress on V79 when its most recently viewed price can disappear or change."""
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

from v67 import stress as previous_stress
from v79 import price_anchor

OUT=ROOT/"results_v79/stress"
KEY=["day","query_index"]
MODELS=("recent_budget",)
REFERENCES=("v67","affordable","blend99")

def original():
    old=previous_stress.original()
    cols=KEY+["n_contacts","recent_budget","v67"]
    new=pd.read_csv(price_anchor.OUT/"per_query.csv.gz",usecols=cols,float_precision="round_trip")
    f=old.merge(new,on=KEY,validate="one_to_one")
    assert len(f)==len(old)==31292
    np.testing.assert_array_equal(f.v67, f.mean_cutoff)
    f["retained_reference"]=f.recent_budget
    return f

def latest(group,a):
    # Independent reference by query and the three inputs that identify a buyer category.
    p,n,h,c,ch,m=(a[:,i] for i in (1,8,10,9,12,13))
    ok=(p>0)&np.isfinite(p)&(m>0)&np.isfinite(m)&(c>=2)&np.isfinite(c)&(ch>=0)&np.isfinite(ch)
    source=ok&(n>0)&(h>=0)&np.isfinite(h)
    def keys(ix):
        return pd.DataFrame(dict(q=group[ix],c=c[ix],ch=ch[ix],m=m[ix]))
    cols=["q","c","ch","m"]
    f=keys(source)
    f["hours"]=h[source]
    f["logp"]=np.log(p[source].astype(float))
    t=f.groupby(cols).hours.transform("min")
    prices=f[f.hours==t].groupby(cols).agg(hours=("hours","first"),logp=("logp","mean"))
    recipients=ok & (n==0) & np.isin(group,np.unique(group[source]))
    ix=pd.MultiIndex.from_frame(keys(recipients).drop_duplicates())
    return prices.loc[prices.index.intersection(ix)]

def price_changes(b,a):
    seen=a[:,8]>0
    time=a[:,10]
    scratch=a.copy()
    original=latest(b.d.group,a)
    # One duplicate per previously viewed item can be treated as an unseen recipient
    # while the original row still supplies its reference. The group keys match the
    # official rule, including tie-averaging. This counterfactual preserves sources
    # but uses the same censored recipient eligibility as the primary stress.
    ix=np.flatnonzero(seen)
    extended=np.concatenate((a[:,:14],a[ix,:14]))
    extended[len(a):,8]=0
    extended_score,_=price_anchor.corrections(np.r_[b.d.group,b.d.group[ix]],extended)
    all_recipient=extended_score[:len(a),0].copy()
    all_recipient[ix]=extended_score[len(a):,0]
    del extended_score,extended
    deltas,protected,cover=[],[],[]
    for cut in s40.CUTS:
        hide=seen&(time<cut)
        scratch[:,8]=a[:,8]
        scratch[hide,8]=0
        change,counts=price_anchor.corrections(b.d.group,scratch)
        deltas.append(change[:,0].copy())
        post=latest(b.d.group,scratch)
        shared=original.index.intersection(post.index)
        before,after=original.loc[shared],post.loc[shared]
        replaced=after.hours.to_numpy() > before.hours.to_numpy()
        size=np.abs(after.logp.to_numpy()-before.logp.to_numpy())
        assert np.all(after.hours>=before.hours)
        protected.append(np.where((~seen)|hide,all_recipient,0.))
        if cut==0:
            first=deltas[-1]
            np.testing.assert_array_equal(protected[0],first)
            assert not replaced.any() and len(original)==len(post)
        coverage=dict(cutoff_hours=cut, all_query_count=len(b.starts),original_anchors=len(original),
                      lost_anchors=len(original)-len(shared),replaced_by_older=int(replaced.sum()),
                      replaced_with_different_price=int((replaced&(size>1e-12)).sum()),
                      unchanged_time=int((~replaced).sum()),new_anchors=len(post)-len(shared),
                      median_abs_log_price_change_after_replacement=float(np.median(size[replaced])) if replaced.any() else None,
                      individual_views_hidden=int(hide.sum()),
                      changed_score_vs_uncensored=int((np.abs(deltas[-1]-first)>1e-14).sum()),
                      originally_modified_queries_losing_all_effect=int((np.logical_or.reduceat(abs(first)>1e-14,b.starts)&
                           ~np.logical_or.reduceat(abs(deltas[-1])>1e-14,b.starts)).sum()),**counts)
        cover.append(coverage)
    return deltas,protected,cover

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
    change = previous_stress.cutoff_deltas(b,base)[0]
    z = u.standardize_by_query(b.d.group, base)
    implicit, cat, affordable, _ = previous_stress.adjustments(b, a, base)
    prices,protected,counts = price_changes(b,a)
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
    score_names = ["recent_budget","v67","affordable","retained_reference"]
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
            v67=anchor+change
            this[:,k,0] = rank(v67+prices[k])
            this[:,k,1] = rank(v67)
            this[:,k,2] = rank(v40 + (cat + affordable[k]))
            this[:,k,3] = rank(v67+protected[k])
        if full:
            np.testing.assert_allclose(this[:, 0, :], archived[score_names], rtol=0, atol=2e-15)
            max_error = abs(this[:, 0, :] - archived[score_names].to_numpy()).max(axis=0).tolist()
        else:
            accum += this
            mix = np.einsum("qkm,k->qm", this, fractions)
            reps.append(dict(day=day, seed=seed, replicate=rep, fraction=float(keep.mean()),
                             v79_vs_v67=float((mix[:,0]-mix[:,1]).mean()),v79_vs_v59=float((mix[:,0]-mix[:,2]).mean())))
    accum /= u.SPEC["seeds"]
    mix = np.einsum("qkm,k->qm", accum, fractions)
    frames = {}
    for key, frame in [(str(c),accum[:,k,:]) for k,c in enumerate(s40.CUTS)]+[("test_mix",mix)]:
        f=archived.copy()
        f[score_names]=frame
        old=previous.loc[(previous.scenario==key)&(previous.period==f"day{day}")&(previous.ref=="affordable")&(previous.model=="mean_cutoff")].iloc[0]
        np.testing.assert_allclose([f.v67.mean(),f.affordable.mean()],[old.ndcg,old.reference],rtol=0,atol=2e-15)
        frames[key] = f
    print("day",day,"replicated",len(fixed),"original errors",max_error,"mixed vs V67",(mix[:,0]-mix[:,1]).mean(),flush=True)
    return frames, counts, reps, dict(unmasked_query_max_abs_error=dict(zip(score_names,max_error)), model_sha=model_sha,
                                     past_training_dates=rediscovery.SPEC["schedule"][str(day)])


compare=previous_stress.compare

def test_day_summary():
    days=np.load(ROOT/"cache/day_test.npy",mmap_mode="r")
    group=np.load(ROOT/"cache/g_test.npy",mmap_mode="r")
    features=np.load(ROOT/"cache/X_test.npy",mmap_mode="r")
    released=json.loads((price_anchor.OUT/"test_coverage.json").read_text())
    rows=[]
    for i,d in enumerate(np.unique(days)):
        idx=np.flatnonzero(days==d)
        a=features[idx]
        g=group[idx]
        info=latest(g,a)
        views=(a[:,8]>0)&(a[:,10]>=0)&np.isfinite(a[:,10])
        row=dict(test_day=int(d),elapsed_day=i,pseudo_cutoff_hours=i*24,queries=len(np.unique(g)),
                 actual_visible_anchors=len(info),median_hours_at_anchor=float(info.hours.median()),
                 mean_hours_at_anchor=float(info.hours.mean()),actual_view_id_rows=int(views.sum()),
                 actual_visible_views_below_scenario_cut=int((views&(a[:,10]<i*24)).sum()),**released[str(d)])
        row["share_queries_changed"]=row["changed_searches"]/row["queries"]
        rows.append(row)
    return pd.DataFrame(rows)

def summaries(frame,scenario,period,rows,contacts):
    rows.extend(compare(frame,scenario,period,MODELS,REFERENCES))
    for flag in (0,1):
        subset=frame.loc[(frame.n_contacts>0)==bool(flag)]
        a=compare(subset,scenario,period,MODELS,["v67"])[0]
        a["with_contact"]=flag
        contacts.append(a)

def main():
    for p in (catalog.OUT/"train.npy",rediscovery.REACH/"train.npy",intent.OUT/"train_modifiers.npy",intent.OUT/"train_query.npy"):
        if not p.is_file():
            raise FileNotFoundError(p)
    OUT.mkdir(parents=True,exist_ok=True)
    original_data=original()
    previous=pd.read_csv(previous_stress.OUT/"summary.csv",float_precision="round_trip")
    audit=json.loads((previous_stress.OUT/"report.json").read_text())
    w=np.array(audit["fractions"])
    np.testing.assert_array_equal(audit["cutoffs"],s40.CUTS)
    real=test_day_summary()
    np.testing.assert_array_equal(real.queries.to_numpy(),audit["test_query_counts"])
    np.testing.assert_allclose(w,real.queries.to_numpy()/real.queries.sum(),rtol=0,atol=1e-15)
    pieces,checks,evidence,reps={}, {},[],[]
    for d in (3,4):
        pieces[d],stats,seed_rows,checks[str(d)]=matched(d,original_data,w,previous)
        evidence.extend(dict(validation_day=d,**a) for a in stats)
        reps.extend(seed_rows)
        gc.collect()
    rows,contacts,diagnostic=[],[],[]
    for name,df in [("all",original_data),("late",original_data.loc[original_data.day>=3])]+[(f"day{d}",original_data.loc[original_data.day==d]) for d in range(5)]:
        summaries(df,"full",name,rows,contacts)
    for key in pieces[3]:
        for name,df in (("day3",pieces[3][key]),("day4",pieces[4][key]),("late",pd.concat([pieces[3][key],pieces[4][key]]))):
            summaries(df,key,name,rows,contacts)
            diagnostic.extend(compare(df,key,name,["recent_budget"],["retained_reference"]))
            diagnostic.extend(compare(df,key,name,["retained_reference"],["v67"]))
    pd.DataFrame(diagnostic).to_csv(OUT/"source_removal.csv",index=False)
    metrics=pd.DataFrame(rows)
    subgroups=pd.DataFrame(contacts)
    metrics.to_csv(OUT/"summary.csv",index=False)
    subgroups.to_csv(OUT/"contact_subgroups.csv",index=False)
    pd.DataFrame(evidence).to_csv(OUT/"visible_anchors.csv",index=False)
    pd.DataFrame(reps).to_csv(OUT/"replicates.csv",index=False)
    age=metrics.loc[(metrics.period=="late")&(metrics.ref=="v67")&metrics.scenario.isin(list(map(str,s40.CUTS)))].copy()
    age["pseudo_cutoff_hours"]=age.scenario.astype(int)
    age=age[["pseudo_cutoff_hours","delta","low95","high95","weighted_delta","weighted_low95","weighted_high95"]].rename(columns={"delta":"proxy_validation_delta"})
    real.merge(age,on="pseudo_cutoff_hours",validate="one_to_one").to_csv(OUT/"test_age.csv",index=False)
    meta=dict(seeds=u.SPEC["seeds"],seed_base=u.SPEC["seed"],retention=.42,cutoffs=s40.CUTS,test_query_weights=w.tolist(),
              verification=checks,coverage=evidence,results=rows,contact_subgroups=contacts,
              method="Retain all evaluated queries. Randomly retain 42% of previous searches under the same masks and fixed V59/V67 adjustments. In V40, V59 and V79 simultaneously clear pre-show individual view flags more recent than each horizon. Recreate the V79 nearest remaining reference from same-query matched category histories, allowing an older price or no anchor and previously seen items to become eligible. Keep supplied category median, count and hours fixed. Always rank before averaging across masks and horizons. Equal eligible query weight; alternative uses V11 odds clipped to [0.2,5]. Confidence intervals cluster by day and full repeat-component.",
              limitations="Repeatedly used historical dates, two late days, pointwise intervals, no independent test labels. Proxy horizon indexes 0..4 since start of test; test_age actual feature coverage is directly observable but its delta is from D3/D4. Source price is the price currently quoted on a viewed item. Historical purchase/view price and hidden views cannot be recovered; category aggregate changes cannot be reconstructed. Contact stratum uses realized targets solely for evaluation. Contact-query NDCG still includes opens and contacts.",
              peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (OUT/"report.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    print(metrics.loc[metrics.scenario.isin(["full","test_mix"]) & metrics.period.isin(["all","late"])].to_string(index=False),flush=True)

def multiplicity():
    from scipy.stats import t
    registry=pd.read_csv(ROOT/"results_v80/comparison.csv",sep=";",usecols=["Раунд"])
    assert len(registry)==234 and {"V79","V80"}.issubset(set(registry["Раунд"]))
    main=pd.read_csv(OUT/"summary.csv")
    main["stratum"]="all_eligible"
    contact=pd.read_csv(OUT/"contact_subgroups.csv")
    contact["stratum"]=np.where(contact.with_contact==1,"contact","no_contact")
    report=pd.concat([main,contact],ignore_index=True)
    report=report[report.scenario.isin(["full","test_mix"]) & report.period.isin(["all","late"])]
    output=[]
    for row in report.itertuples():
        df=row.clusters-1
        for m in (234,702):
            record=dict(scenario=row.scenario,period=row.period,stratum=row.stratum,ref=row.ref,
                        models=234,comparisons=m,clusters=row.clusters,n=row.n)
            for prefix in ("","weighted_"):
                delta=getattr(row,prefix+"delta")
                se=(getattr(row,prefix+"high95")-getattr(row,prefix+"low95"))/(2*t.ppf(.975,df))
                c=t.ppf(1-.025/m,df)
                if se>0:
                    p=min(1.,m*2*t.sf(abs(delta/se),df))
                else:
                    p=1. if delta==0 else 0.
                record.update({prefix+"delta":delta,prefix+"corrected_lo":delta-c*se,
                               prefix+"corrected_hi":delta+c*se,prefix+"corrected_p":p})
            output.append(record)
    pd.DataFrame(output).to_csv(OUT/"published_adjustment.csv",index=False)

if __name__=="__main__":
    if "--adjust-only" not in sys.argv:
        main()
    multiplicity()
