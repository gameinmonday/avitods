"""Freeze D0-trained top tens without labels; independently verify and measure on D4."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[name]="1"

import argparse
import csv
import gc
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import resource
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

PROJECT=Path(__file__).resolve().parents[1]
BRANCHES=("rules","linear","neural","tilted","routed")
MODELS=tuple(f"{b}_{layer}" for b in BRANCHES for layer in (67,81))
CUTS=(0,24,48,72,96)
# Pre-existing V81 design weights: test-query date shares, independent of D4 labels.
SHARES=np.array([5965,6255,5627,6107,5414],dtype=float)/29368
DQ=4
MASKS=12
SEED=20261212
ENC_PAD=255


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


def top_tens(encoder,scores):
    # _blocks holds lexical-item ordered, equally sized queries; stable score sorting
    # yields the contest's exact tie break. Store relative row positions for scoring later.
    out=np.full((len(encoder.starts),10),ENC_PAD,dtype="uint8")
    for q,rows in encoder._blocks:
        width=min(rows.shape[1],10)
        order=np.argsort(-scores[rows],axis=1,kind="stable")[:,:width]
        selected=np.take_along_axis(rows,order,axis=1)
        out[q,:width]=selected-encoder.starts[q,None]
    return out


def freeze(dst,scratch,work,observer=None):
    from v27 import uncertainty as u
    from v31 import intent
    from v39 import rewrite
    from v30.fresh import signals
    from v40.implicit import variants as implicit
    from v45.catalog import variants as catalogue
    from v59.rediscovery import signal
    from v67.vote import swap
    from v81.window import changes
    assert u.ROOT==dst
    assert json.loads((work/"provenance/split.json").read_text())==dict(train_days=[0],prediction_day=4,skipped=[1,2,3],training_rows=696351,evaluation_rows=646811)
    for part,day in (("train",0),("test",4)):
        assert np.all(np.load(dst/f"cache/day_{part}.npy",mmap_mode="r")==day)
    with gzip.open(dst/"data/test.csv.gz","rt") as f:
        assert "target" not in next(csv.reader(f))
    for p in ("results_v31/intent/test_modifiers.npy","results_v31/intent/test_query.npy","results_v45/catalog/test.npy","results_v58/reach/test.npy"):
        if not (dst/p).is_file():
            raise FileNotFoundError(p)
    receipt=json.loads((dst/"gap_scores/predictions.json").read_text())
    old=dst/"routed_scores"
    routed_receipt=json.loads((old/"predictions.json").read_text())
    for n in ("blend99",*(f"{b}_{i}" for b in BRANCHES[:3] for i in (67,81))):
        assert receipt["files"][n]==routed_receipt["files"][n]
    def old_score(name):
        p=old/f"{name}.npy"
        assert sha(p)==routed_receipt["files"][name]
        return np.load(p,mmap_mode="r")
    b=u.Boundary("test",labels=False)
    assert b.d.y is None and b.sizes.max()<ENC_PAD and len(b.d.rows)==646811
    encoder=u.PreparedNDCG(b.d.group,b.d.item,np.zeros(len(b.d.rows),dtype="int8"))
    scratch.mkdir(exist_ok=True,parents=True)
    arr=np.lib.format.open_memmap(scratch/"masked.npy",mode="w+",dtype="uint8",
                                   shape=(MASKS,len(CUTS),len(MODELS),len(b.starts),10))
    plain=np.zeros((len(MODELS)+1,len(b.starts),10),dtype="uint8")
    np.testing.assert_array_equal(b.blend99,old_score("blend99"))
    plain[0]=top_tens(encoder,b.blend99)
    for i,name in enumerate(MODELS):
        plain[i+1]=top_tens(encoder,old_score(name))
    a=u.array(b)
    base=b.predict(.25)[0]
    pp=[np.load(dst/f"gap_networks/{s}.npy",mmap_mode="r") for s in (20262,67031,67049)]
    np.testing.assert_array_equal(swap(b,b.v12,pp[:1],1),base)
    change=swap(b,b.v12,[np.mean(pp,axis=0)],1)-base
    raw22,x,names=u.make(b)
    coefpath=dst/"results_v23/contrast/day2.json"
    coef=json.loads(coefpath.read_text())
    assert list(coef)==["gap",*names]
    vec=np.asarray(list(coef.values()))
    residual=u.linear_predict(np.zeros_like(raw22),x,vec)
    route_path=dst/"results_v27/domain/test.npy"
    lock=json.loads((dst/"v98/weights.json").read_text())
    assert lock["training_days"]==[0] and list(lock["coefs"])==["gap",*names]
    assert sha(route_path)==lock["domain"]["test_sha256"]
    tilted_residual=u.linear_predict(np.zeros_like(raw22),x,np.asarray(list(lock["coefs"].values())))
    odds=np.load(route_path)
    route=odds[b.d.group]<1
    route_query=route[b.starts]
    assert int(route_query.sum())==lock["domain"]["odds_below_1_test"]
    del x;gc.collect()
    zbase=u.standardize_by_query(b.d.group,base)
    offer=u.components(a,u.array(b,"offer_shape","v2/cache"))
    bulk,revisit=offer["bulk"],offer["revisit"]
    del offer
    fresh=signals(a)["fresh"]
    catalog=catalogue(b,a,base)["catalog"]
    clock=u.Clock(b,a)
    model,netsha=u.ckpt(2) # this identifier loads the validated through_day0 checkpoint
    assert netsha==receipt["through_day0_sha256"]
    updates=[]; coverage=[]
    for cut in CUTS:
        scratch_a=a.copy()
        hidden=(a[:,8]>0)&(a[:,10]<cut)
        scratch_a[hidden,8]=0
        budget=changes(b.d.group,scratch_a)[0]["two_days"]
        if cut>=48:
            assert np.all(budget==0)
        updates.append((implicit(b,scratch_a,base)["implicit"],signal(b,scratch_a)["affordable"],budget))
        coverage.append(dict(hours=cut,individual_views_hidden=int(hidden.sum()),budget_affected_items=int(np.count_nonzero(budget)),
                             budget_affected_queries=int(np.logical_or.reduceat(budget!=0,b.starts).sum())))
    del scratch_a
    exact=[];retentions=[]
    for rep in range(-1,MASKS):
        keep=np.random.default_rng(SEED+113*DQ+max(rep,0)).random(len(b.starts))<(1 if rep<0 else .42)
        if rep>=0:
            retentions.append(float(keep.mean()))
        prev,valid,lag=u.prior_rows(clock,keep)
        data=u.network_features(b,a,prev,valid,lag,base,zbase)
        nn,_=u.neural_predict(data,model)
        rules=data.v21+bulk+revisit
        if rep<0:
            np.testing.assert_array_equal(rules,raw22)
            np.testing.assert_array_equal(rules,old_score("v22"))
        neural=nn+bulk+revisit
        tilted=rules+tilted_residual
        layers=(rules,rules+residual,neural,tilted,np.where(route,tilted,neural))
        def cached(bb,aa):
            assert bb is b and aa is a
            return prev,valid.copy(),lag
        with patch.object(intent,"previous",side_effect=cached),patch.object(rewrite,"previous",side_effect=cached):
            r=rewrite.variants(b,a,base)["retain"]
        for j,(imp,avail,delta) in enumerate(updates[:1] if rep<0 else updates):
            early=fresh+r+imp
            for k,v in enumerate(layers):
                s67=v+early+catalog+avail+change
                if rep<0:
                    for col,score in enumerate((s67,s67+delta)):
                        ix=2*k+col
                        np.testing.assert_array_equal(score,old_score(MODELS[ix]))
                        exact.append(MODELS[ix])
                elif BRANCHES[k]=="routed":
                    # One route per query: choosing the already ranked branch is exactly
                    # equivalent to sorting that branch's scores for each whole query.
                    for col in (0,1):
                        arr[rep,j,2*k+col]=np.where(route_query[:,None],arr[rep,j,6+col],arr[rep,j,4+col])
                else:
                    arr[rep,j,2*k]=top_tens(encoder,s67)
                    arr[rep,j,2*k+1]=top_tens(encoder,s67+delta) if np.any(delta) else arr[rep,j,2*k]
                if observer is not None and BRANCHES[k]=="routed":
                    # Optional downstream diagnostic. Do not pass outcome data into this step.
                    observer(b,a,encoder,rep,j,s67+delta)
        print("full verified" if rep<0 else f"masked rankings {rep+1}/{MASKS}",flush=True)
    arr.flush()
    del arr
    np.save(scratch/"plain.npy",plain)
    write_json(scratch/"frozen.json",dict(files={name:sha(scratch/name) for name in ("plain.npy","masked.npy")},
        branches=list(MODELS),dtype="uint8; 255 padding",full_score_exact=exact,unmasked_991_exact=True,cutoffs=CUTS,
        cut_coverage=coverage,replica_history_fraction=retentions,same_v81_seed_base=SEED,mask_day=DQ,masks=MASKS,
        test_query_weights=SHARES.tolist(),linear_weight_sha256=sha(coefpath),network_weight_sha256=netsha,
        cluster_sha256=sha(old/"clusters.npy"),original_predictions_sha256=sha((dst/"gap_scores/predictions.json")),
        full_routed_predictions_sha256=sha(old/"predictions.json"),routing_odds_sha256=sha(route_path),
        eligible_training_dates_routed=lock["training_days"],routing_weights_sha256=sha(dst/"v98/weights.json"),
        masked_top10_input_labels=False,peak_freeze_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))


def measure(dst,scratch,work,out,observer=None):
    from evaluate import PreparedNDCG,group_starts
    from v27.uncertainty import ci
    metadata=json.loads((scratch/"frozen.json").read_text())
    for name,signature in metadata["files"].items():
        assert sha(scratch/name)==signature
    # Attach the D4 labels only now, checking both original string keys on every row.
    key=["search_id","item_id"]
    test=pd.read_csv(dst/"data/test.csv.gz",usecols=key+["day"],dtype={k:str for k in key},keep_default_na=False)
    parts=[]
    for ch in pd.read_csv(PROJECT/"data/train.csv.gz",usecols=key+["day","target"],dtype={k:str for k in key},keep_default_na=False,chunksize=140000):
        parts.append(ch.loc[ch.day==4])
    truth=pd.concat(parts)
    assert test.day.eq(4).all() and not test.duplicated(key).any()
    np.testing.assert_array_equal(truth.index,np.load(work/"provenance/test_rows.npy"))
    np.testing.assert_array_equal(test[key].to_numpy(),truth[key].to_numpy())
    group=np.load(dst/"cache/g_test.npy");item=np.load(dst/"cache/item_test.npy")
    np.testing.assert_array_equal(group_starts(group),group_starts(pd.factorize(test.search_id)[0]))
    np.testing.assert_array_equal(item,test.item_id.groupby(group).rank(method="first").to_numpy()-1)
    y=truth.target.to_numpy()
    m=PreparedNDCG(group,item,y)
    eligible=m.ideal>0
    assert eligible.sum()==6397
    contact=np.maximum.reduceat(y,m.starts)[eligible]==3
    rawclusters=dst/"gap_scores/clusters.npy"
    assert sha(rawclusters)==metadata["cluster_sha256"]
    cluster=np.load(rawclusters)[eligible]
    base_starts=m.starts[eligible,None]
    idcg=m.ideal[eligible]
    def values(rank):
        idx=rank[eligible]
        ok=idx!=ENC_PAD
        pos=base_starts+np.where(ok,idx,0)
        return ((y[pos]*ok*m.discount).sum(axis=1))/idcg
    plain=np.load(scratch/"plain.npy",mmap_mode="r")
    original=np.stack([values(arr) for arr in plain],axis=1)
    names=("blend99",*MODELS)
    rawscore=pd.read_csv(PROJECT/"results_v98/gap/scores_routed.csv").query('reference=="blend99"').set_index("model")
    for i,name in enumerate(names):
        raw=np.load(dst/f"routed_scores/{name}.npy",mmap_mode="r")
        np.testing.assert_allclose(original[:,i],m.per_query(raw)[eligible],atol=4e-16,rtol=0)
        np.testing.assert_allclose(original[:,i].mean(),rawscore.loc[name,"ndcg"],atol=5.1e-13,rtol=0)
    by_cut=np.zeros((len(CUTS),eligible.sum(),len(names)))
    arr=np.load(scratch/"masked.npy",mmap_mode="r")
    reps=[]
    for r in range(MASKS):
        sub=np.empty_like(by_cut)
        sub[:,:,0]=original[:,0]
        for j in range(len(CUTS)):
            for i in range(len(MODELS)):
                sub[j,:,i+1]=values(arr[r,j,i])
        by_cut+=sub
        scores=np.einsum("s,sqm->qm",SHARES,sub)
        reps.append(dict(replicate=r,**dict(zip(names,scores.mean(axis=0).tolist()))))
    by_cut/=MASKS
    mix=np.einsum("s,sqm->qm",SHARES,by_cut)
    if observer is not None:
        return observer(values,original,by_cut,mix,contact,cluster)
    summaries=[];comparisons=[]
    route=np.load(dst/"results_v27/domain/test.npy")[m.group_ids[eligible]]<1
    pairs=len(names)*(len(names)-1)//2
    from scipy.stats import t
    for scenario,s in [("full",original)]+[(str(c),by_cut[j]) for j,c in enumerate(CUTS)]+[("test_mix",mix)]:
        for stratum,mask in (("all",np.ones(len(cluster),bool)),("contact",contact),("no_contact",~contact),("routed_to_tilted",route),("routed_to_neural",~route)):
            v=s[mask];g=cluster[mask];w=np.ones(len(g))
            for i,n in enumerate(names):
                summaries.append(dict(scenario=scenario,stratum=stratum,model=n,queries=len(v),ndcg=float(v[:,i].mean())))
            for j,i in itertools.combinations(range(len(names)),2):
                diff=v[:,i]-v[:,j]
                c=ci(diff,w,g)
                se=(c["ci95"][1]-c["mean"])/t.ppf(.975,c["clusters"]-1)
                q=t.ppf(1-.025/pairs,c["clusters"]-1)
                comparisons.append(dict(scenario=scenario,stratum=stratum,model=names[i],reference=names[j],
                    n=len(v),clusters=c["clusters"],delta=c["mean"],low95=c["ci95"][0],high95=c["ci95"][1],
                    bonferroni55_low95=c["mean"]-q*se,bonferroni55_high95=c["mean"]+q*se,
                    wins=int((diff>1e-14).sum()),losses=int((diff< -1e-14).sum())))
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(summaries).to_csv(out/"scores.csv",index=False)
    pd.DataFrame(comparisons).to_csv(out/"paired.csv",index=False)
    pd.DataFrame(reps).to_csv(out/"replicates.csv",index=False)
    metadata.update(training_date=0,score_date=4,excluded_days=[1,2,3],rows=len(y),queries=len(eligible),
        eligible=int(eligible.sum()),eligible_contacts=int(contact.sum()),eligible_clusters=len(np.unique(cluster)),
        interval="Paired query NDCG differences, clustered on the original full D4 repeat graph. Bonferroni55 covers 55 pairs within one stratum and scenario only. No V11 weights or mixed-day training used.",
        limitations="One observed day previously inspected, known hyperparameters and historical priors. Item-flag censoring keeps the supplied category aggregates fixed. D4 queries are never removed from evaluation, but visibility of their impressions as history is random. Repeated masks are not independent validation days.")
    write_json(out/"audit.json",metadata)
    print(pd.DataFrame(summaries).query("scenario in ['full','test_mix'] and stratum=='all'").to_string(index=False))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("freeze","measure"))
    cli.add_argument("--isolated",type=Path,default=Path("/tmp/scoring98"))
    cli.add_argument("--work",type=Path,default=Path("/tmp/gap98"))
    args=cli.parse_args();dst=args.isolated.resolve();work=args.work.resolve()
    assert dst!=PROJECT and (dst/".isolated98").read_text()==str(work)
    sys.path.insert(0,str(dst))
    scratch=dst/"shift99"
    if args.stage=="freeze":
        freeze(dst,scratch,work)
    else:
        measure(dst,scratch,work,PROJECT/"results_v99")

if __name__=="__main__":
    main()
