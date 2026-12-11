"""Calibrate contact conditional on engagement, with a full-day label maturity gap."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import lightgbm as lgb
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, paired_delta
from v10.tiny_contacts import probabilities
from v42.returning import Boundary, experiment, sample40, write
from v45.catalog import variants as catalog
from v46.protect import against45

OUT = ROOT / "results_v55/conversion"
METHODS = ["conversion", "conversion_plain"]
COLS = ["log_price", "price_percentile", "age_days", "category", "log_views", "prior_item_views",
        "hours_since_view", "log_category_views", "budget_gap", "location_share", "pctr_percentile",
        "category_view_share", "log_alternatives_viewed", "relative_repeat", "availability_vs_cat_recency",
        "engagement_log_odds", "catalogue_penalty"]
PARAMS = dict(objective="binary", num_leaves=3, max_depth=2, learning_rate=.06, min_data_in_leaf=140,
              lambda_l2=12., max_bin=31, deterministic=True, force_col_wise=True, num_threads=1,
              verbosity=-1, seed=5591, metric="None")
SPEC = {"primary":METHODS[0], "control":METHODS[1], "features":COLS,"params":PARAMS,"trees":36,
        "anchor":"V45", "training":"Restrict to target in {1,3}; learn P(contact | engagement), target 3 vs target 1.",
        "offset":"Log(P3/P1) from held-out tiny forecasts; calibrate a global intercept to mature weighted events before fitting trees.",
        "objective":"Weighted BCE over engaged rows. Primary uses inverse ideal DCG of the complete search, control uses unit event weight.",
        "inference":"V45 + 0.60 * clip(log(1+2*adjusted_contact) - log(1+2*offset_contact), -.12, .12)",
        "schedule":{"0":[],"1":[],"2":[0],"3":[0,1],"4":[0,1,2],"test":[0,1,2,3,4]},
        "stability":"Report both late dates, five D3 folds, V11 test-odds, contact subset, and three D4 refits each omitting one mature date.",
        "gate":"Positive primary D2, D3, D4, D3 >=3 fold wins, weighted late and pooled improvements vs V45"}


def arrays(b,a,cat):
    probs=probabilities(b.d).astype(np.float64)
    logit=np.log(np.clip(probs[:,2],1e-9,1.))-np.log(np.clip(probs[:,1],1e-9,1.))
    open_logit=np.log(np.maximum(probs[:,1]+probs[:,2],1e-9))-np.log(np.maximum(probs[:,0],1e-9))
    seen=np.nan_to_num(a[:,8],nan=0.0)
    alternatives=np.maximum(np.repeat(np.add.reduceat((seen>0).astype(np.int32),b.starts),b.sizes)-(seen>0),0)
    most=np.repeat(np.maximum.reduceat(seen,b.starts),b.sizes)
    repeat=(seen/np.maximum(1.,most)).clip(0,1)
    availability=np.log1p(a[:,12]/(24*np.maximum(a[:,2],.1)))
    cols=[np.log1p(a[:,1]),a[:,23],a[:,2],a[:,3],np.log1p(a[:,7]),seen,a[:,10],np.log1p(a[:,9]),
          a[:,14],a[:,35],a[:,16],a[:,11],np.log1p(alternatives),repeat,availability,open_logit,cat]
    return np.column_stack(cols).astype(np.float32),logit


def mature(b,x,prior):
    y=b.d.y
    use=y>0
    ideal=PreparedNDCG(b.d.group,b.d.item,y).ideal
    iw=1./np.repeat(np.maximum(1.,ideal),b.sizes)[use]
    return x[use],prior[use],(y[use]==3).astype(np.float32),iw


def fit(hist,days,weighted):
    if not days: return None
    x,prior,labels,inverse=(np.concatenate([hist[day][col] for day in days]) for col in range(4))
    w=inverse/inverse.mean() if weighted else np.ones_like(inverse)
    intercept=brentq(lambda c: w@(expit(prior+c)-labels),-16,16)
    data=lgb.Dataset(x,label=labels,weight=w,init_score=prior+intercept,feature_name=COLS,
                     categorical_feature=["category"],params=PARAMS)
    model=lgb.train(PARAMS,data,num_boost_round=SPEC["trees"])
    return intercept,model


def update(model,x,prior):
    if model is None: return np.zeros(len(prior),dtype=np.float64)
    c,trees=model
    lp=prior+c
    corr=trees.predict(x,raw_score=True,num_threads=1)
    delta=np.log1p(2*expit(lp+corr))-np.log1p(2*expit(lp))
    return .60*np.clip(delta,-.12,.12)


class Backtest:
    def __init__(self):
        self.past={}
        self.audit={}
        self.jackknife={}

    def __call__(self,b,a,base):
        day=int(b.d.name)
        days=SPEC["schedule"][str(day)]
        assert all(j<=day-2 for j in days)
        cat=catalog(b,a,base)["catalog"].astype(float)
        x,prior=arrays(b,a,cat)
        output={}
        for name in METHODS:
            delta=update(fit(self.past,days,name=="conversion"),x,prior)
            output[name]=cat+delta
        if day==4:
            for omitted in days:
                subset=[j for j in days if j!=omitted]
                self.jackknife[omitted]=update(fit(self.past,subset,True),x,prior)
        self.past[day]=mature(b,x,prior)
        self.audit[day]={"train_days":days, "train_events":int(sum(len(self.past[j][2]) for j in days)),
                         "train_contacts":int(sum(self.past[j][2].sum() for j in days)),
                         "scored":len(prior),"changed_primary":int(np.count_nonzero(output["conversion"]!=cat))}
        print(day,self.audit[day],flush=True)
        return output

    def verify_d4(self):
        b=Boundary(4,labels=True)
        a,base,v40=sample40(b);v45=v40+catalog(b,a,base)["catalog"]
        m=PreparedNDCG(b.d.group,b.d.item,b.d.y)
        reference=m.per_query(v45)
        return {str(j):paired_delta(m.per_query(v45+delta),reference) for j,delta in self.jackknife.items()}


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("stage",choices=["evaluate","test"])
    opt=cli.parse_args()
    if opt.stage=="test":
        intercept=json.loads((OUT/"test_model.json").read_text())["intercept"]
        model=lgb.Booster(model_file=str(OUT/"test_model.txt"))
        b=Boundary("test",labels=False);a,base,v40=sample40(b)
        cat=catalog(b,a,base)["catalog"].astype(float);x,prior=arrays(b,a,cat)
        np.save(OUT/"pred_test.npy",v40+cat+update((intercept,model),x,prior))
        return
    bt=Backtest()
    experiment("v55/conversion.py",SPEC,bt,OUT)
    against45(OUT,METHODS)
    versus=json.loads((OUT/"against_v45.json").read_text())["conversion"]
    win=bool(all(versus["days"][str(d)]["vs_v45"]["mean"]>0 for d in [2,3,4]) and versus["fold_wins"]>=3 and
             all(versus[k]["weighted_vs_v45"]["mean"]>0 for k in ["late","all"]))
    check={"maturity":bt.audit,"day4_omitted_training_date":bt.verify_d4(),"gate_passed":win}
    write(OUT/"stability.json",check)
    if win:
        intercept,model=fit(bt.past,[0,1,2,3,4],True)
        model.save_model(str(OUT/"test_model.txt"));write(OUT/"test_model.json",{"intercept":intercept})
    print(check["day4_omitted_training_date"],"gate",win,flush=True)

if __name__=="__main__": main()
