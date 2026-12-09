"""Diagnostic NDCG and probability scores for the single, predeclared candidate on day 3."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from evaluate import paired_delta
from v2.ensemble import write_json
from v3.common import Rows, cache_file, d3_metric
from v4.gate import Candidate, CHAMPION, ROOT, load_scores, sha

OUT=ROOT/"v6/selection/tiny_decision"


def binary_stats(prob: np.ndarray, truth: np.ndarray, baseline: float) -> dict:
    p=np.asarray(prob,dtype=np.float64)
    t=np.asarray(truth,dtype=np.float64)
    safe=np.clip(p,1e-15,1-1e-15)
    b=float(np.clip(baseline,1e-15,1-1e-15))
    # Quantile bins keep the plot/report informative for rare events. Tied
    # predictions stay in one bin and empty intervals are omitted.
    edges=np.unique(np.quantile(p,np.arange(1,10)/10))
    bins=np.searchsorted(edges,p,side="right")
    table=[]
    for j in np.unique(bins):
        mask=bins==j
        table.append({"rows":int(mask.sum()),"mean_p":float(p[mask].mean()),
                      "action_rate":float(t[mask].mean())})
    return {"rows":len(p),"mean_p":float(p.mean()),"action_rate":float(t.mean()),
            "brier":float(np.mean((p-t)**2)),
            "log_loss":float(-np.mean(t*np.log(safe)+(1-t)*np.log1p(-safe))),
            "constant_early_train_probability":baseline,
            "constant_brier":float(np.mean((baseline-t)**2)),
            "constant_log_loss":float(-np.mean(t*np.log(b)+(1-t)*np.log1p(-b))),
            "quantile_ece":float(sum(x["rows"]*abs(x["action_rate"]-x["mean_p"]) for x in table)/len(p)),
            "quantile_bins":table}


def logistic_calibrator(train_pctr: np.ndarray, truth: np.ndarray, eval_pctr: np.ndarray) -> tuple[np.ndarray,dict]:
    x=np.asarray(train_pctr,dtype=np.float64)
    t=np.asarray(truth,dtype=np.float64)
    finite=np.isfinite(x)
    mean=float(x[finite].mean())
    scale=max(float(x[finite].std()),1e-8)
    z=(np.where(finite,x,mean)-mean)/scale
    def objective(coef):
        raw=coef[0]+coef[1]*z
        resid=expit(raw)-t
        loss=(np.logaddexp(0.,raw).sum()-np.einsum("i,i->",raw,t))/len(t)
        grad=np.array([resid.mean(),np.einsum("i,i->",z,resid)/len(t)])
        return float(loss),grad
    prior=np.clip(t.mean(),1e-8,1-1e-8)
    opt=minimize(objective,[np.log(prior/(1-prior)),0.],jac=True,method="L-BFGS-B",
                 options={"maxiter":100,"ftol":1e-14,"gtol":1e-10})
    if not opt.success:
        raise RuntimeError(f"pCTR logistic calibration failed: {opt.message}")
    slope=float(opt.x[1]/scale)
    intercept=float(opt.x[0]-slope*mean)
    proba=expit(intercept+slope*np.where(np.isfinite(eval_pctr),eval_pctr.astype(np.float64),mean))
    return proba,{"input":"raw pctr","fit_rows":len(t),"positive_rows":int(t.sum()),
                  "raw_intercept":intercept,"raw_slope":slope,"pctr_missing_imputation":mean,
                  "missing_train":int((~finite).sum())}


def multiclass(prob: np.ndarray, labels: np.ndarray, target: np.ndarray, metric) -> dict:
    losses=-np.log(np.clip(prob[np.arange(len(labels)),labels],1e-15,1))
    brier=np.square(prob-target).sum(axis=1)
    return {"multiclass_log_loss":float(losses.mean()),"multiclass_brier_sum":float(brier.mean()),
            "query_macro_log_loss":float(np.mean(np.add.reduceat(losses,metric.starts)/metric.sizes)),
            "query_macro_brier_sum":float(np.mean(np.add.reduceat(brier,metric.starts)/metric.sizes))}


def assess(spec: Candidate, probabilities: str | None) -> dict:
    rows=Rows("d3")
    metric,eligible,fold=d3_metric(rows)
    score=spec.scores(rows)
    raw=metric.per_query(score)[eligible]
    base=metric.per_query(load_scores(CHAMPION,None,rows.group.shape))[eligible]
    pctr=rows.features("X",["pctr"])[:,0]
    report={"score_file_sha256":sha(ROOT/spec.valid),"training_evaluation_day":3,"all_impressions":len(score),"queries":len(eligible),
            "positive_queries":int(eligible.sum()),"ndcg":float(raw.mean()),"v3_allfit_ndcg":float(base.mean()),
            "pctr_ndcg":metric.mean(pctr),"raw_minus_v3_allfit":paired_delta(raw,base)}
    if spec.fold_valid:
        oof=np.empty_like(raw)
        for k in range(5):
            part=fold==k
            oof[part]=metric.per_query(spec.scores(rows,k))[eligible][part]
        report["standalone_fold_oof_ndcg"]=float(oof.mean())
    if probabilities is not None:
        matrix=np.load(ROOT/probabilities,mmap_mode="r")
        if matrix.shape!=(rows.source_len,3):
            raise ValueError(f"{probabilities} requires all canonical validation rows, columns [P0,P1,P3]")
        p=np.asarray(matrix[rows.score_idx],dtype=np.float64)
        if not np.isfinite(p).all() or np.any(p<0) or np.any(p>1):
            raise ValueError("invalid action probabilities")
        np.testing.assert_allclose(p.sum(axis=1),1.,atol=2e-6,rtol=0)
        t=metric.y
        classes=np.array([0,1,3])
        category=np.searchsorted(classes,t)
        if not np.array_equal(classes[category],t):
            raise ValueError("unexpected label")
        early_day=cache_file(rows.cache,"day_train")<3
        early=cache_file(rows.cache,"y_train")[early_day]
        prior=np.array([(early==cls).mean() for cls in classes])
        expected=p[:,1]+3*p[:,2]
        target=np.eye(3,dtype=np.float64)[category]
        columns=json.loads((rows.cache/"names.json").read_text())
        early_pctr=cache_file(rows.cache,"X_train")[:,columns.index("pctr")][early_day]
        any_action,any_fit=logistic_calibrator(early_pctr,early>0,pctr)
        conditional_contact,contact_fit=logistic_calibrator(early_pctr[early>0],early[early>0]==3,pctr)
        calibrated=np.column_stack([1-any_action,any_action*(1-conditional_contact),any_action*conditional_contact])
        constant=np.broadcast_to(prior,p.shape)
        report["probabilities"]={"path":probabilities,"file_sha256":sha(ROOT/probabilities),"log_loss_floor":1e-15,"order":classes.tolist(),
             "eval_rows":"all day-3 impressions, including zero-action queries",
             "class_prevalences":target.mean(axis=0).tolist(),"mean_estimates":p.mean(axis=0).tolist(),
             "prior_days_0_to_2":prior.tolist(),
             **multiclass(p,category,target,metric),
             "constant":multiclass(constant,category,target,metric),
             "calibrated_pctr":{"fit_days":[0,1,2],"any_fit":any_fit,"contact_given_any_fit":contact_fit,
                                **multiclass(calibrated,category,target,metric),
                                "expected_gain_ndcg":metric.mean(calibrated[:,1]+3*calibrated[:,2]),
                                "mean_estimates":calibrated.mean(axis=0).tolist(),
                                "any_action":binary_stats(any_action,t>0,float(prior[1:].sum())),
                                "contact":binary_stats(calibrated[:,2],t==3,float(prior[2]))},
             "constant_log_loss":float(-np.log(prior[category]).mean()),
             "constant_brier_sum":float(np.square(prior-target).sum(axis=1).mean()),
             "expected_gain_ndcg":metric.mean(expected),"max_abs_score_minus_expected":float(np.max(np.abs(score-expected))),
             "any_action":binary_stats(p[:,1:].sum(axis=1),t>0,float(prior[1:].sum())),
             "contact":binary_stats(p[:,2],t==3,float(prior[2]))}
        report["probabilities"]["model_minus_calibrated_pctr"] = {}
        for label,model_loss,ref_loss in (
            ("log_loss",-np.log(np.clip(p[np.arange(len(t)),category],1e-15,1)),
                        -np.log(np.clip(calibrated[np.arange(len(t)),category],1e-15,1))),
            ("brier_sum",np.square(p-target).sum(axis=1),np.square(calibrated-target).sum(axis=1)),
        ):
            per_model=np.add.reduceat(model_loss,metric.starts)/metric.sizes
            per_ref=np.add.reduceat(ref_loss,metric.starts)/metric.sizes
            report["probabilities"]["model_minus_calibrated_pctr"][label]={
                "micro_delta":float((model_loss-ref_loss).mean()),
                "query_macro_paired":paired_delta(per_model,per_ref)}
    OUT.mkdir(exist_ok=True,parents=True)
    write_json(OUT/"standalone.json",report)
    return report
