"""Causal pairwise ranking correction for close-scoring exact-model electronics listings."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from evaluate import PreparedNDCG, group_starts, paired_delta
from v9.pctr_gate import references, make_predictors
from v12.text_margin import predict as v12_score
from v15.boost_devices import build, FAMILIES, ALIASES, PREFIX, QUALIFIERS, UNITS, query_model, title_flags

OUT=ROOT/"results_v15/boost"
K, MAX_OFFSET, MAX_GAP = 12, 3, .40
RIDGE, SHRINK = .20, .35
TERMS = ["family","model_core","exact_configuration","conflicting_configuration","early_exact",
         "cheaper_than_exact_peers","typical_exact_peer_price","both_exact_cheaper",
         "both_exact_typical_price","one_exact_typical_price"]


def lock():
    OUT.mkdir(exist_ok=True,parents=True)
    spec = {"anchor":"released V12 text_margin", "train_days":"all strictly earlier days; day0 has no learned correction",
            "types":FAMILIES, "normalization":ALIASES,"model_prefix":sorted(PREFIX),"version_qualifiers":sorted(QUALIFIERS),
            "units_excluded":sorted(UNITS), "terms":TERMS, "minimum_list_size":7,"minimum_exact_peers":2,
            "cutoff":K,"max_rank_distance":MAX_OFFSET,"max_anchor_score_gap":MAX_GAP,"lambda_l2":RIDGE,
            "shrink":SHRINK,"target":"direction of unequal observed gains; |gain diff|/full IDCG * absolute top10 discount difference",
            "offset":"V12 score(upper) - V12 score(lower)", "fit":"weighted logistic mean with L2 penalty; zero for no informative pairs",
            "apply":"signed average pair probability change rescaled by shrink; original top12 membership preserved",
            "source_sha256":[hashlib.sha256((Path(__file__).parent / f).read_bytes()).hexdigest() for f in ["boost_devices.py","boost_pairs.py"]]}
    path=OUT/"recipe.json"
    if path.exists() and json.loads(path.read_text()) != spec:
        raise ValueError("Recipe differs from locked experiment")
    if not path.exists():
        path.write_text(json.dumps(spec,ensure_ascii=False,indent=2))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_table(g, item, anchor, flags, prices):
    starts=group_starts(g)
    sizes=np.diff(np.r_[starts,len(g)])
    nmatch=np.add.reduceat(flags[:,2],starts,dtype=np.int32)
    supported=np.flatnonzero((sizes>=7)&(nmatch>=2))
    u,v,qi,delta_disc,features=[],[],[],[],[]
    discounts=np.r_[1/np.log2(np.arange(2,12)),0.,0.]
    floor=np.full(len(g), -np.inf)
    for k in supported:
        a=starts[k]; n=sizes[k]
        local=np.arange(a,a+n)
        order=local[np.lexsort((item[local],-anchor[local]))]
        top=order[:K]
        if n>K:
            floor[top]=np.nextafter(anchor[order[K]],np.inf)
        pair_a,pair_b=np.triu_indices(len(top),k=1)
        keep=(pair_b-pair_a<=MAX_OFFSET)&(anchor[top[pair_a]]-anchor[top[pair_b]]<=MAX_GAP)
        if not keep.any():
            continue
        ra,rb=pair_a[keep],pair_b[keep]
        f=flags[local].astype(np.float64)
        price=prices[local]
        ok=np.isfinite(price)&(price>0)
        peers=(f[:,2]>0)&ok
        cheap=np.zeros(n); typical=np.zeros(n)
        if peers.sum()>=2:
            lp=np.log(np.where(ok,price,1.))
            peer_pos=np.flatnonzero(peers)
            ref=np.full(n,np.median(lp[peer_pos]))
            for peer in peer_pos:
                ref[peer]=np.median(lp[peer_pos[peer_pos!=peer]])
            cheap[ok]=np.clip((ref[ok]-lp[ok])/np.log(4.),-1,1)
            typical[ok]=1-np.abs(cheap[ok])
        fc=np.column_stack([f,cheap,typical])
        upper,lower=top[ra],top[rb]
        left,right=fc[upper-a],fc[lower-a]
        diff=left-right
        both=(left[:,2]*right[:,2])
        one=np.abs(diff[:,2])
        x=np.column_stack([diff,both*diff[:,5],both*diff[:,6],one*diff[:,6]])
        features.append(x)
        u.extend(upper);v.extend(lower);qi.extend([k]*len(ra))
        delta_disc.extend(discounts[ra]-discounts[rb])
    return (np.asarray(u,dtype=np.int64),np.asarray(v,dtype=np.int64),np.asarray(qi,dtype=np.int32),
            np.asarray(delta_disc),np.concatenate(features) if features else np.empty((0,len(TERMS))),floor,len(supported))


def fit(history):
    if not history:
        return np.zeros(len(TERMS))
    x,margin,sign,w=(np.concatenate(blocks) for blocks in zip(*history))
    if not len(w) or not w.sum():
        return np.zeros(len(TERMS))
    w=w/w.sum()
    def loss(beta):
        zz=-sign*(margin+x@beta)
        objective=w@np.logaddexp(0., zz)+.5*RIDGE*float(beta@beta)
        gradient=x.T@(-w*sign*expit(zz))+RIDGE*beta
        return objective,gradient
    result=minimize(loss,np.zeros(len(TERMS)),jac=True,method="L-BFGS-B",options={"ftol":1e-14,"gtol":1e-9})
    if not result.success: raise ValueError(result.message)
    return result.x


def summary(df):
    return {"n":len(df),"candidate":float(df.candidate.mean()),"v12":float(df.v12.mean()),"blend99":float(df.blend99.mean()),
            "vs_v12":paired_delta(df.candidate,df.v12),"vs_blend99":paired_delta(df.candidate,df.blend99),
            "wins":int((df.candidate>df.v12).sum()),"losses":int((df.candidate<df.v12).sum())}


def run(test):
    assert query_model("Galaxy S23 Ultra") == ("galaxy","s23",("ultra",))
    assert title_flags(query_model("iPhone 13 Pro"),"Айфон 13 Pro 128 ГБ")[2]
    assert not title_flags(query_model("iphone 13 pro"),"Apple iPhone 13 256 ГБ")[2]
    digest=lock()
    print("locked",digest,flush=True)
    split="test" if test else "train"
    flags_path=OUT/f"typed_{split}.npy"
    if not flags_path.exists(): build(ROOT,OUT,split)
    flags=np.load(flags_path,mmap_mode="r")
    days=np.load(ROOT/"cache"/f"day_{split}.npy",mmap_mode="r")
    raw=np.load(ROOT/"cache"/f"X_{split}.npy",mmap_mode="r")
    names=json.loads((ROOT/"cache/names.json").read_text())
    phrase=np.load(ROOT/f"results_v9/text/phrase_{split}.npy",mmap_mode="r")
    history=[];reports={};tables=[]
    expected=None if test else pd.read_csv(ROOT/"results_v12/text_margin/per_query.csv.gz",
                                           usecols=["query_index","candidate","blend99"],float_precision="round_trip").set_index("query_index")
    for day in (["test"] if test else range(5)):
        rows=np.arange(len(days)) if test else np.flatnonzero(days==day)
        g,item,y,v3,tiny,pctr,_=references(day)
        base=make_predictors(g,v3,tiny,pctr)[0]
        anchor=v12_score(g,item,base,phrase[rows])
        u,v,qi,dc,x,floor,ns=pair_table(g,item,anchor,flags[rows],raw[rows,names.index("price")])
        margin=anchor[u]-anchor[v]
        beta=np.array(json.loads((OUT/"fit_final.json").read_text())["beta"]) if test else fit(history)
        change=expit(margin+x@beta)-expit(margin)
        adj=np.bincount(u,weights=change,minlength=len(g))-np.bincount(v,weights=change,minlength=len(g))
        count=np.bincount(u,minlength=len(g))+np.bincount(v,minlength=len(g))
        score=anchor.copy()
        changed=adj!=0
        score[changed]=np.maximum(floor[changed],score[changed]+SHRINK*adj[changed]/count[changed])
        if not np.isfinite(score).all(): raise ValueError("Nonfinite prediction")
        np.save(OUT/f"pred_{day if test else 'day'+str(day)}.npy",score)
        if test: return
        m=PreparedNDCG(g,item,y);eligible=m.ideal>0
        direction=y[u].astype(float)-y[v].astype(float)
        w=np.abs(direction)*dc/np.maximum(1,m.ideal[qi])
        informative=w>0
        history.append((x[informative],margin[informative],np.sign(direction[informative]),w[informative]))
        table=pd.DataFrame({"query_index":m.group_ids[eligible],"day":day,"v12":m.per_query(anchor)[eligible],
                            "blend99":m.per_query(base)[eligible],"candidate":m.per_query(score)[eligible]})
        historic=expected.loc[table.query_index]
        np.testing.assert_allclose(table.v12,historic.candidate,rtol=0,atol=1e-14)
        np.testing.assert_allclose(table.blend99,historic.blend99,rtol=0,atol=1e-14)
        reports[str(day)]={**summary(table),"beta":beta.tolist(),"supported_queries":ns,"pairs":len(u),
                           "supervised_pairs_appended_after_prediction":int(informative.sum()),"score_changes":int(changed.sum())}
        tables.append(table)
        print(day,ns,len(u),int(informative.sum()),reports[str(day)]["vs_v12"]["mean"],flush=True)
    all_queries=pd.concat(tables,ignore_index=True)
    all_queries.to_csv(OUT/"per_query.csv.gz",index=False,float_format="%.17g")
    (OUT/"report.json").write_text(json.dumps({"frozen":digest,"days":reports,"all":summary(all_queries),
                                               "forward":summary(all_queries[all_queries.day>0])},indent=2))
    (OUT/"fit_final.json").write_text(json.dumps({"days":[0,1,2,3,4],"beta":fit(history).tolist()},indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["freeze","evaluate","test"])
    a=cli.parse_args()
    if a.stage=="freeze": print(lock())
    else: run(a.stage=="test")
