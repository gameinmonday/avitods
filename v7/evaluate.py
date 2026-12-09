"""Evaluate forced positive tiny shares and a tiny-featured shortlist on fixed V3 query folds."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"v3"))
from evaluate import PreparedNDCG, paired_delta, standardize_by_query
from v2.ensemble import Split, write_json
from v3.common import Rows, d3_metric, mixture
from v3.release import PackingReference, KEYS, TYPES, export_files
from v4.gate import Candidate, CHAMPION, load_scores, sha

OUT=ROOT/"results_v7"
CACHE=ROOT/"v7/cache"
V3=ROOT/"v3"
TINY=ROOT/"v6/tiny"
GRID=(.01,.025,.05,.10,.20)
FOLDS=5
SEED=374021


@dataclass
class Ranking:
    per: np.ndarray
    top: np.ndarray

    @classmethod
    def empty(cls,n: int):
        return cls(np.full(n,np.nan),np.full((n,10),-1,dtype=np.int32))

    def filtered(self,mask: np.ndarray):
        return Ranking(self.per[mask],self.top[mask])

    def insert(self,mask: np.ndarray,source: Ranking) -> None:
        self.per[mask]=source.per
        self.top[mask]=source.top


class Evaluator:
    def __init__(self,rows,metric: PreparedNDCG):
        self.rows=rows
        self.metric=metric
        self.query_index=np.repeat(np.arange(len(metric.sizes),dtype=np.int32),metric.sizes)
        pos=np.arange(len(self.query_index))-np.repeat(metric.starts,metric.sizes)
        self.top_slots=pos<10
        self.top_col=pos[self.top_slots]
        self.top_query=self.query_index[self.top_slots]
        self.top_starts=np.r_[0,np.minimum(metric.sizes,10).cumsum()[:-1]]

    def rank(self,scores: np.ndarray) -> Ranking:
        values=np.asarray(scores)
        if values.shape!=self.query_index.shape or not np.isfinite(values).all():
            raise ValueError("one finite score per row is required")
        ranked=np.lexsort((self.rows.item,-values,self.query_index))[self.top_slots]
        top=np.full((len(self.metric.sizes),10),-1,dtype=np.int32)
        top[self.top_query,self.top_col]=self.rows.item[ranked]
        dcg=np.add.reduceat(self.metric.y[ranked]*self.metric.discount[self.top_col],self.top_starts)
        ndcg=np.divide(dcg,self.metric.ideal,out=np.full_like(dcg,np.nan),where=self.metric.ideal>0)
        return Ranking(ndcg,top)


def changes(rank: Ranking,base: Ranking) -> dict:
    diff=rank.top!=base.top
    sets=np.sort(rank.top,axis=1)!=np.sort(base.top,axis=1)
    return {"queries":int(len(diff)),"changed_top1":int(diff[:,0].sum()),
            "changed_top10_order":int(diff.any(axis=1).sum()),"changed_top10_set":int(sets.any(axis=1).sum()),
            "top10_positions_changed":int(diff.sum())}


def summary(rank: Ranking,base: Ranking,fold: np.ndarray | None=None) -> dict:
    eligible=np.isfinite(base.per)
    if not np.array_equal(eligible,np.isfinite(rank.per)):
        raise ValueError("rankings must cover the same eligible queries")
    r,b=rank.filtered(eligible),base.filtered(eligible)
    result={"ndcg":float(r.per.mean()),"baseline_ndcg":float(b.per.mean()),
            "delta":paired_delta(r.per,b.per),"changes_eligible":changes(r,b)}
    if not np.all(eligible):
        result["changes_all"]=changes(rank,base)
    if fold is not None:
        if len(fold)!=len(r.per):
            raise ValueError("expected one fold id per eligible query")
        deltas=[float((r.per[fold==k]-b.per[fold==k]).mean()) for k in range(FOLDS)]
        result["fold_deltas"]=deltas
        result["fold_wins"]=sum(delta>0 for delta in deltas)
    return result


def z_grid(group,base,tiny):
    z0=standardize_by_query(group,base)
    z1=standardize_by_query(group,tiny)
    for w in GRID:
        yield w,(1-w)*z0+w*z1


def best_weight(means: dict[float,float]) -> float:
    return next(w for w in GRID if means[w]>=max(means.values())-1e-14)


def blend_stage() -> None:
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    rows=Rows("d3")
    metric,eligible,fold=d3_metric(rows)
    e=Evaluator(rows,metric)
    tiny=rows.read_path(str(TINY/"pred_valid.npy"))
    n=int(eligible.sum())
    base_oof=Ranking.empty(n)
    tuned_oof=Ranking.empty(n)
    fixed={w:Ranking.empty(n) for w in GRID}
    fold_choices=[]
    for k in range(FOLDS):
        holdout=fold==k
        base=load_scores(CHAMPION,k,rows.group.shape)
        ref=e.rank(base).filtered(eligible)
        base_oof.insert(holdout,ref.filtered(holdout))
        train_means={}
        for w,pred in z_grid(rows.group,base,tiny):
            rank=e.rank(pred).filtered(eligible)
            train_means[w]=float(rank.per[~holdout].mean())
            fixed[w].insert(holdout,rank.filtered(holdout))
        chosen=best_weight(train_means)
        tuned_oof.insert(holdout,fixed[chosen].filtered(holdout))
        fold_choices.append({"fold":k,"chosen_share":chosen,"train_ndcg":train_means[chosen]})
    base=load_scores(CHAMPION,None,rows.group.shape)
    ref=e.rank(base)
    np.testing.assert_allclose(ref.per,metric.per_query(base),rtol=0,atol=2e-15,equal_nan=True)
    full={w:summary(e.rank(pred),ref) for w,pred in z_grid(rows.group,base,tiny)}
    weight=best_weight({w:s["ndcg"] for w,s in full.items()})
    report={"baseline":"v3","grid":GRID,"heldout_eligible_queries":n,"all_day3_queries":len(eligible),
            "fit_weight_all_day3":weight,"fold_choices":fold_choices,
            "tuned_oof":summary(tuned_oof,base_oof,fold),
            "fixed_oof":{w:summary(r,base_oof,fold) for w,r in fixed.items()},
            "allfit":full}
    write_json(OUT/"day3_blends.json",report)
    dest=CACHE/"blend_oof.npz"
    tmp=dest.with_suffix(".partial.npz")
    np.savez(tmp,query=metric.group_ids[eligible],fold=fold,base_per=base_oof.per,base_top=base_oof.top,
             tuned_per=tuned_oof.per,tuned_top=tuned_oof.top)
    tmp.replace(dest)
    print("Fixed full-day weight",weight,"cross-fitted gain",report["tuned_oof"]["delta"],flush=True)


def choose_stage(spec: Candidate, control: Candidate | None) -> None:
    if (OUT/"choice.json").exists():
        old=read_report("choice.json")
        if old.get("integrated")!=vars(spec) or old.get("control")!=(vars(control) if control else None):
            raise ValueError("the day-3 choice is already frozen with a different candidate")
        files={"v3":V3/"final_valid.npy","tiny":TINY/"pred_valid.npy","integrated":ROOT/spec.valid}
        if any(sha(p)!=old["source_validation_sha256"][k] for k,p in files.items()):
            raise ValueError("the scored inputs have changed since the day-3 freeze")
        print("Previously frozen:",old["selected_family"],old["simple_weight"])
        return
    blend=read_report("day3_blends.json")
    rows=Rows("d3")
    metric,eligible,fold=d3_metric(rows)
    e=Evaluator(rows,metric)
    with np.load(CACHE/"blend_oof.npz") as saved:
        np.testing.assert_array_equal(saved["query"],metric.group_ids[eligible])
        np.testing.assert_array_equal(saved["fold"],fold)
        baseline=Ranking(saved["base_per"],saved["base_top"])
        tuned=Ranking(saved["tuned_per"],saved["tuned_top"])
    direct=Ranking.empty(len(fold))
    ctrl=Ranking.empty(len(fold)) if control else None
    for k in range(FOLDS):
        valid=fold==k
        direct.insert(valid,e.rank(spec.scores(rows,k)).filtered(eligible).filtered(valid))
        if control:
            ctrl.insert(valid,e.rank(control.scores(rows,k)).filtered(eligible).filtered(valid))
    full_ref=e.rank(load_scores(CHAMPION,None,rows.group.shape))
    full=e.rank(spec.scores(rows))
    versus_tuned=summary(direct,tuned,fold)
    selected="tiny_shortlist" if versus_tuned["delta"]["mean"]>1e-14 else "simple_blend"
    out={"frozen":True,"selected_family":selected,"simple_weight":blend["fit_weight_all_day3"],
         "grid":GRID,"rule":"higher matched day-3 OOF mean; simple_blend on ties within 1e-14; baseline excluded",
         "simple_tuned_oof_vs_v3":blend["tuned_oof"],"integrated":vars(spec),
         "integrated_oof_vs_v3":summary(direct,baseline,fold),"integrated_oof_vs_tuned_simple":versus_tuned,
         "integrated_full_day3_vs_v3":summary(full,full_ref),
         "source_validation_sha256":{"v3":sha(V3/"final_valid.npy"),"tiny":sha(TINY/"pred_valid.npy"),
                                     "integrated":sha(ROOT/spec.valid)},
         "control":vars(control) if control else None}
    if control:
        out["integrated_oof_vs_control"]=summary(direct,ctrl,fold)
        out["control_oof_vs_v3"]=summary(ctrl,baseline,fold)
        out["integrated_full_day3_vs_control"]=summary(full,e.rank(control.scores(rows)))
    frame={"query_index":metric.group_ids[eligible],"fold":fold,"v3":baseline.per,
           "crossfit_positive_blend":tuned.per,"integrated":direct.per}
    if ctrl is not None:
        frame["integrated_control"]=ctrl.per
    pd.DataFrame(frame).to_csv(OUT/"day3_oof.csv.gz",index=False,float_format="%.17g")
    write_json(OUT/"choice.json",out)
    print("Frozen",selected,"positive-simple weight",out["simple_weight"],"integrated minus tuned",versus_tuned["delta"])


def read_report(name: str) -> dict:
    return json.loads((OUT/name).read_text())


def day4(choice: dict) -> dict:
    rows=Split(4)
    metric=PreparedNDCG(rows.group,rows.item,rows.y)
    e=Evaluator(rows,metric)
    base=rows.read({"valid":str(V3/"final_valid.npy")})
    tiny=rows.read({"valid":str(TINY/"pred_valid.npy")})
    ref=e.rank(base)
    n=int((metric.ideal>0).sum())
    folds=np.empty(n,dtype=np.int8)
    folds[np.random.default_rng(SEED).permutation(n)]=np.arange(n)%FOLDS
    simple={}
    selected_simple=None
    for w,pred in z_grid(rows.group,base,tiny):
        rank=e.rank(pred)
        simple[w]=summary(rank,ref,folds)
        if w==choice["simple_weight"]:
            selected_simple=rank
    integrated=e.rank(rows.read(choice["integrated"]))
    selected=integrated if choice["selected_family"]=="tiny_shortlist" else selected_simple
    report={"evaluation_day":4,"historical_period_previously_audited":True,
            "fold_definition":"five seeded descriptive blocks of eligible queries; models and choices fixed before audit",
            "queries":len(metric.ideal),"eligible_queries":n,"v3":float(np.nanmean(ref.per)),
            "tiny_standalone":metric.mean(tiny),"pctr":metric.mean(rows.pctr),"fixed_shares":simple,
            "integrated_vs_v3":summary(integrated,ref,folds),
            "integrated_vs_positive_simple":summary(integrated,selected_simple,folds),
            "selected_family":choice["selected_family"],"selected_vs_v3":summary(selected,ref,folds)}
    if choice["control"]:
        ctrl=e.rank(rows.read(choice["control"]))
        report["integrated_vs_control"]=summary(integrated,ctrl,folds)
        report["control_vs_v3"]=summary(ctrl,ref,folds)
    return report


def export_one(folder: Path, pred: np.ndarray, base: np.ndarray, family: str, old_hash: str, choice: dict) -> dict:
    details=export_files(ROOT/"data",folder,pred,base,[family],sha(OUT/"choice.json"),old_hash)
    details={k.replace("v2_manifest_hash","choice_sha256").replace("v2","v3"):v for k,v in details.items()}
    details["family"]=family
    details["applied_simple_share"]=choice["simple_weight"] if family=="simple_blend" else None
    details["submission_path"]=str((folder/"submission-top10.txt").relative_to(ROOT))
    write_json(folder/"export.json",details)
    return details


def release_stage() -> None:
    choice=read_report("choice.json")
    if not choice["frozen"]:
        raise ValueError("freeze day3 selection first")
    files={"v3":V3/"final_valid.npy","tiny":TINY/"pred_valid.npy","integrated":ROOT/choice["integrated"]["valid"]}
    if any(sha(p)!=choice["source_validation_sha256"][k] for k,p in files.items()):
        raise ValueError("validation predictions changed after selection")
    write_json(OUT/"validation.json",day4(choice))
    rows=Rows("test")
    base=rows.read_path(str(V3/"final_test.npy"))
    tiny=rows.read_path(str(TINY/"pred_test.npy"))
    simple=mixture(rows.group,base,tiny,choice["simple_weight"])
    old_packed=ROOT/"results_v3/submission-top10.txt"
    old_hash=sha(old_packed)
    if old_hash!=json.loads((ROOT/"results_v3/export.json").read_text())["packed_sha256"]:
        raise ValueError("the released V3 artifact changed")
    raw_test=pd.read_csv(ROOT/"data/test.csv.gz",usecols=KEYS,dtype=TYPES,keep_default_na=False)[KEYS]
    reference=PackingReference(raw_test)
    checked=reference.verify(old_packed,base)
    widths=np.minimum(reference.sizes,10)
    qt=np.repeat(np.arange(len(widths)),widths)
    pos=np.arange(len(checked))-np.repeat(reference.top_starts,widths)
    original=np.full((len(widths),10),-1,dtype=np.int32)
    original[qt,pos]=checked
    candidates={"simple_blend":simple,"tiny_shortlist":rows.read(choice["integrated"])}
    selected=choice["selected_family"]
    other=next(f for f in candidates if f!=selected)
    for family in (other,selected):
        folder=OUT if family==selected else OUT/family
        pred=candidates[family]
        details=export_one(folder,pred,base,family,old_hash,choice)
        new=np.full_like(original,-1)
        new[qt,pos]=reference.indices(pred)
        details["queries_with_changed_top10_set_vs_v3"]=int((np.sort(original,axis=1)!=np.sort(new,axis=1)).any(axis=1).sum())
        details["top10_positions_changed_vs_v3"]=int((original!=new).sum())
        details["selected_on_day3"]=family==selected
        details["independently_verified_baseline_positions"]=len(checked)
        if family==selected:
            details["other_submission_path"]=str((OUT/other/"submission-top10.txt").relative_to(ROOT))
        write_json(folder/"export.json",details)
        print("Verified",details["submission_path"],details["packed_sha256"],"changed orders",details["queries_with_changed_top10_order_vs_v3"])


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="stage",required=True)
    sub.add_parser("blend")
    ch=sub.add_parser("choose")
    ch.add_argument("--integrated-valid",default="v7/shortlist/pred_valid.npy")
    ch.add_argument("--integrated-fold",default="v7/shortlist/pred_fold{fold}.npy")
    ch.add_argument("--integrated-test",default="v7/shortlist/pred_test.npy")
    ch.add_argument("--integrated-early",default="v7/shortlist/pred_early.npy")
    ch.add_argument("--control-valid")
    ch.add_argument("--control-fold")
    sub.add_parser("audit")
    sub.add_parser("release")
    a=p.parse_args()
    if a.stage=="blend":
        blend_stage()
    elif a.stage=="choose":
        if bool(a.control_valid)!=bool(a.control_fold):
            raise ValueError("provide both control validation and fold paths")
        spec=Candidate("tiny_shortlist",a.integrated_valid,a.integrated_early,a.integrated_test,a.integrated_fold)
        ctrl=Candidate("control",a.control_valid,"","",a.control_fold) if a.control_valid else None
        choose_stage(spec,ctrl)
    elif a.stage=="audit":
        choice=read_report("choice.json")
        if not choice["frozen"]:
            raise ValueError("freeze day3 selection first")
        write_json(OUT/"validation.json",day4(choice))
    else:
        release_stage()


if __name__=="__main__":
    main()
