"""Cross-fitted query covariate shift diagnostics for fixed ranking predictions."""
from pathlib import Path
import json
import os
import sys
import hashlib

for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_v11/shift"
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG
from v9.fusion import Features

ID = "search_id"
FEATURES = ["category","list_size","history_share","known_share","history_missing_share","known_missing_share",
            "pctr_mean","pctr_median","pctr_std","pctr_max","query_chars","query_tokens"]
STRUCT = ["list_size","history_share","pctr_mean","query_chars","query_tokens"]
BLOCKS = {"category":["category"],"result_size":["list_size"],
          "history":["history_share","known_share","history_missing_share","known_missing_share"],
          "pctr":["pctr_mean","pctr_median","pctr_std","pctr_max"],
          "query_length":["query_chars","query_tokens"]}
MODELS = ["blend_1pct","text","neural","fusion"]
SENSITIVITIES = {"strict":[.5,2.], "primary":[.2,5.], "wide":[.1,10.]}
PARAM = dict(objective="binary",num_leaves=7,min_data_in_leaf=175,learning_rate=.045,
             lambda_l2=10,max_bin=63,verbosity=-1,num_threads=1,deterministic=True,
             force_col_wise=True,seed=4729)


def query_table(split):
    """No action labels or raw query/title words are read into the classifier."""
    columns = [ID,"day","category","pctr","query","user_history_present","user_known"]
    chunks = []
    carry = None
    def compact(frame):
        if not len(frame): return
        gb = frame.groupby(ID,sort=False)
        out = gb.agg(day=("day","first"), category=("category","first"),list_size=("pctr","size"),
                     history_share=("user_history_present","mean"),known_share=("user_known","mean"),
                     history_missing_share=("history_missing","mean"),known_missing_share=("known_missing","mean"),
                     pctr_mean=("pctr","mean"),pctr_median=("pctr","median"),
                     pctr_std=("pctr","std"),pctr_max=("pctr","max"),query=("query","first"))
        if gb.day.nunique().max()!=1 or gb.category.nunique().max()!=1:
            raise ValueError("Mixed day or category within query")
        out["pctr_std"] = out.pctr_std.fillna(0.)
        out["query_chars"] = out["query"].str.len()
        out["query_tokens"] = out["query"].str.count(r"\w+")
        chunks.append(out.drop(columns="query"))
    source = ROOT / "data" / f"{split}.csv.gz"
    for frame in pd.read_csv(source,usecols=columns, dtype={ID:str,"query":str},
                             keep_default_na=False, low_memory=False, chunksize=120000):
        for name, flag in (("user_history_present", "history_missing"), ("user_known", "known_missing")):
            values = pd.to_numeric(frame[name].replace("", np.nan), errors="raise")
            frame[flag] = values.isna().astype("uint8")
            frame[name] = values.fillna(0.).astype("float32")
        if carry is not None: frame=pd.concat((carry,frame), ignore_index=True)
        last=frame[ID].eq(frame[ID].iloc[-1])
        compact(frame.loc[~last])
        carry=frame.loc[last]
    compact(carry)
    all_q=pd.concat(chunks).reset_index()
    if all_q[ID].duplicated().any() or not all_q[ID].is_monotonic_increasing:
        raise ValueError("Expected complete, contiguous, ordered queries")
    if all_q[FEATURES].isna().any().any(): raise ValueError("Missing query feature")
    return all_q


def describe(train, test):
    cats=[]
    profile=[]
    test_cat=test.category.value_counts(normalize=True)
    for name,q in [("test",test),("pooled",train)]+[(str(d),x) for d,x in train.groupby("day")]:
        cat=q.category.value_counts(normalize=True)
        tv=float((cat.subtract(test_cat,fill_value=0).abs()).sum()/2)
        row={"source":name,"queries":len(q),"category_TV_vs_test":tv}
        for feature in STRUCT:
            values=q[feature]
            row[feature+"_mean"]=float(values.mean())
            row[feature+"_p50"]=float(values.median())
            row[feature+"_p90"]=float(values.quantile(.9))
        row["history_status_missing_fraction"]=float(q.history_missing_share.mean())
        row["queries_with_history_fraction"]=float((q.history_share>0).mean())
        row["size_35_fraction"]=float((q.list_size==35).mean())
        row["size_50_fraction"]=float((q.list_size==50).mean())
        row["size_over_35_fraction"]=float((q.list_size>35).mean())
        row["one_candidate_fraction"]=float((q.list_size==1).mean())
        row["query_missing_fraction"]=float((q.query_chars==0).mean())
        profile.append(row)
        cats.extend({"source":name,"category":int(c),"fraction":float(f)} for c,f in cat.items())
    pd.DataFrame(profile).to_csv(OUT/"feature_profiles.csv",index=False)
    pd.DataFrame(cats).to_csv(OUT/"categories.csv",index=False)
    return profile


def density_ratio(train,test,with_history=True):
    names = FEATURES if with_history else [name for name in FEATURES if name not in BLOCKS["history"]]
    combined=pd.concat([train[names],test[names]],ignore_index=True)
    domain=np.r_[np.zeros(len(train),np.uint8),np.ones(len(test),np.uint8)]
    raw_prob=np.full(len(domain),np.nan)
    fold_ids=np.full(len(domain),-1,dtype=np.int8)
    auc_fold=[]
    shuffled_predictions={k:np.full(len(domain),np.nan) for k in BLOCKS} if with_history else {}
    for f,(fit,hold) in enumerate(StratifiedKFold(5,shuffle=True,random_state=4729).split(domain,domain)):
        weights=len(fit)/(2*np.bincount(domain[fit])[domain[fit]])
        ds=lgb.Dataset(combined.iloc[fit],label=domain[fit],weight=weights,categorical_feature=["category"])
        m=lgb.train(PARAM,ds,num_boost_round=85)
        raw_prob[hold]=m.predict(combined.iloc[hold],num_threads=1)
        rng = np.random.default_rng(31192 + f)
        shuffled = rng.permutation(len(hold))
        for name,output in shuffled_predictions.items():
            cols = BLOCKS[name]
            perturbed = combined.iloc[hold].copy()
            perturbed.loc[:,cols] = perturbed[cols].to_numpy()[shuffled]
            output[hold] = m.predict(perturbed, num_threads=1)
        fold_ids[hold]=f
        auc_fold.append(float(roc_auc_score(domain[hold],raw_prob[hold])))
    if (fold_ids<0).any() or not np.isfinite(raw_prob).all(): raise ValueError("Missing held-out probabilities")
    p=np.clip(raw_prob,1e-8,1-1e-8)
    odds=p[:len(train)]/(1-p[:len(train)])
    balanced_w=len(domain)/(2*np.bincount(domain)[domain])
    return odds,fold_ids[:len(train)],dict(
        roc_auc=float(roc_auc_score(domain,p)),
        heldout_block_permutation_auc_drop={
            name:float(roc_auc_score(domain,p)-roc_auc_score(domain,values))
            for name,values in shuffled_predictions.items()},
        ess_all_after_clip=ess(np.clip(odds,*SENSITIVITIES["primary"])),
        roc_auc_by_fold=auc_fold,
        balanced_logloss=float(log_loss(domain,p,sample_weight=balanced_w)),
        source_queries=len(train),target_queries=len(test),
        source_oof_mean_probability=float(p[:len(train)].mean()),target_oof_mean_probability=float(p[len(train):].mean()),
        raw_odds_quantiles=np.quantile(odds,[0,.01,.1,.5,.9,.99,1]).tolist(),
        raw_mean_odds=float(odds.mean()),primary_clip_fraction=float(((odds<.2)|(odds>5.)).mean()))


def read_fixed_scores():
    """Open previously locked fixed outputs only after the domain weights exist."""
    q=pd.read_csv(ROOT/"results_all_days/per_query.csv.gz",usecols=["day","query_index",ID,"blend_1pct"],
                  dtype={ID:str},float_precision="round_trip")
    text=pd.read_csv(ROOT/"results_v9/text/per_query.csv.gz",usecols=["day","query_index","anchor","candidate"],
                     float_precision="round_trip").rename(columns={"candidate":"text"})
    q=q.merge(text,on=["day","query_index"],validate="one_to_one")
    if not np.allclose(q.anchor,q.blend_1pct,atol=1e-12,rtol=0): raise ValueError("Text reference mismatch")
    fdir=ROOT/"results_v9/fusion"
    spec=json.loads((fdir/"choice.json").read_text())
    frozen=json.loads((fdir/"audit.json").read_text())
    if spec["recipe"]!=frozen["recipe"] or frozen["frozen_sha256"]!=hashlib.sha256((fdir/"choice.json").read_bytes()).hexdigest():
        raise ValueError("Fusion recipe and audit do not match")
    neural=json.loads((ROOT/"results_v9/neural/report.json").read_text())
    checked=pd.read_csv(fdir/"days.csv").set_index("day")
    parts=[]
    for day in range(5):
        h=Features(day,labels=True)
        m=PreparedNDCG(h.d.group,h.d.item,h.d.y)
        use=m.ideal>0
        fusion=m.per_query(h.predict(spec["recipe"]))[use]
        rn=np.load(ROOT/f"results_v9/neural/day{day}.npy",mmap_mode="r")
        neural_values=m.per_query(rn)[use]
        if abs(fusion.mean()-checked.loc[day,"fusion"])>1e-12 or abs(neural_values.mean()-neural[str(day)]["ndcg"])>1e-12:
            raise ValueError("Replayed fixed score differs from locked audit")
        parts.append(pd.DataFrame({"day":day,"query_index":m.group_ids[use],"fusion":fusion,"neural":neural_values}))
    out=q.merge(pd.concat(parts),on=["day","query_index"],validate="one_to_one")
    if len(out)!=31292: raise ValueError("Missing eligible queries")
    return out


def ess(w):
    return float(w.sum()**2 / np.square(w).sum())


def weighted_results(q, raw, convention):
    if convention=="unweighted": w=np.ones(len(q))
    else: w=np.clip(raw,*SENSITIVITIES[convention])
    row=dict(eligible=len(q),ess=ess(w),ess_fraction=ess(w)/len(q),weighted_scores={},delta_vs_99_1={})
    for k in MODELS:
        vals=q[k].to_numpy()
        diff=vals-q.blend_1pct.to_numpy()
        mu=np.average(diff,weights=w)
        se=np.sqrt(len(w)/(len(w)-1)*np.sum((w*(diff-mu))**2))/w.sum()
        row["weighted_scores"][k]=float(np.average(vals,weights=w))
        row["delta_vs_99_1"][k]={"delta":float(mu),"ci95":[float(mu-1.96*se),float(mu+1.96*se)]}
    return row


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    train=query_table("train");test=query_table("test")
    if len(set(train[ID]) & set(test[ID])): raise ValueError("Same query appears in both domains")
    profiles=describe(train,test)
    domain_report={}
    for name,sub in [("pooled",train)]+[(str(d),g) for d,g in train.groupby("day")]:
        odds,fold,diag=density_ratio(sub,test)
        alt,alt_fold,alt_diag=density_ratio(sub,test,with_history=False)
        if not np.array_equal(fold,alt_fold): raise ValueError("Ablation folds differ")
        diag["without_history"]=alt_diag
        domain_report[name]=diag
        key="pooled" if name=="pooled" else "per_day"
        train.loc[sub.index,key+"_odds"]=odds
        train.loc[sub.index,key+"_no_history_odds"]=alt
        train.loc[sub.index,key+"_fold"]=fold
        print(name,'AUC',diag["roc_auc"],'clip',diag["primary_clip_fraction"],flush=True)
    score=read_fixed_scores()
    odds_cols=[f"{label}_{suffix}" for label in ("pooled","per_day") for suffix in ("odds","no_history_odds")]
    joined=score.merge(train[[ID,"day",*odds_cols]],on=[ID,"day"],validate="one_to_one")
    if len(joined)!=len(score): raise ValueError("Query score/weight key mismatch")
    query_out=train[[ID,"day","pooled_fold","per_day_fold",*odds_cols]].copy()
    query_out.to_csv(OUT/"oof_query_odds.csv.gz",index=False,float_format="%.12g")
    grouped=[("pooled",joined,"pooled_odds")]+[(str(d),g,"per_day_odds") for d,g in joined.groupby("day")]
    summary={}
    for key,sub,col in grouped:
        summary[key]={param:weighted_results(sub,sub[col].to_numpy(),param) for param in ("unweighted",*SENSITIVITIES)}
    table = []
    for key,sub,col in grouped:
        a = summary[key]["primary"]
        to = a["delta_vs_99_1"]["text"]
        alt = weighted_results(sub,sub[col.replace("_odds","_no_history_odds")].to_numpy(),"primary")
        summary[key]["primary_without_history"] = alt
        at = alt["delta_vs_99_1"]["text"]
        diag = domain_report[key]
        table.append(dict(source=key,auc=diag["roc_auc"],auc_no_history=diag["without_history"]["roc_auc"],
                     largest_permutation_drop=max(diag["heldout_block_permutation_auc_drop"],key=diag["heldout_block_permutation_auc_drop"].get),
                     source_odds_clipped_fraction=diag["primary_clip_fraction"],
                     eligible=a["eligible"],ess=a["ess"],ess_no_history=alt["ess"],
                     delta_text=to["delta"],low95=to["ci95"][0],high95=to["ci95"][1],
                     delta_text_no_history=at["delta"],low95_no_history=at["ci95"][0],high95_no_history=at["ci95"][1]))
    pd.DataFrame(table).to_csv(OUT/"shift_table.csv",index=False)
    metadata=dict(
        independent_fold_unit="Complete search, exactly one feature vector per search. Five stratified folds, one CPU.",
        features=FEATURES,classifier={**PARAM,"rounds":85},
        density_ratio="Equal total training weight per domain in each fit. Held-out odds p/(1-p) estimate test/train query covariate-density ratio.",
        feature_profile="pCTR is first averaged over listings within each search and then averaged equally over searches. Category TV is half the L1 distance between the categorical shares. Query text contributes only character and token counts.",
        history_mask="Missing user_history_present/user_known produces a separate missing-share feature and a zero presence flag. History share means explicitly present divided by all rows.",
        dates="Dates identify evaluation slices only. No IDs, dates, words, outcomes or model predictions are domain features.",
        weights="Pooled uses a test-vs-all-trained-queries domain model. Each day uses its own test-vs-day model. The same test queries occur in all comparisons.",clips=SENSITIVITIES,
        ci="Approximate independent-query paired sandwich intervals, conditional on fitted odds. No model selection, odds-estimation or between-day uncertainty term.",
        interpretation="Weighted performance is a retrospective sensitivity estimate under conditional stability of outcomes given these measured covariates. The competition target set has no observed outcome labels.",
        protocols="Day 0 uses two opposite search-held-out halves. Day 3 uses archived out-of-fold component weights; the text and fusion specifications had used days 0-2 for selection. Day 4 scores remain retrospective.",
        permutation="For each held fold move an entire feature block together across held-out search vectors, keep its within-block correlations, evaluate its AUC drop without changing the model.",
        ablation="Refit the same five fold classifiers on the same rows after removing history/known flags and both missing indicators. Report its own odds, ESS and paired text NDCG.",
        estimator_checks="Each V9 fusion and neural daily unweighted NDCG matched its locked report; V9 text used archived per-query results. The 99/1 reference matched text on every eligible query.")
    (OUT/"report.json").write_text(json.dumps({"method":metadata,"profiles":profiles,"domain":domain_report,"ndcg":summary},
                                              indent=2,allow_nan=False)+"\n")
    print("pooled",json.dumps(summary["pooled"]["primary"]),flush=True)


if __name__=="__main__":
    main()
