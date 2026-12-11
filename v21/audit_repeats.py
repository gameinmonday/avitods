"""Audit strict per-item chronology, buyer-proxy collisions and query-cluster uncertainty."""
import argparse
import gc
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import t as student_t

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results_v21/audit"
sys.path.insert(0,str(ROOT))
from v20.recent import previous,correction
from v21.fatigue import additions

NAMES=json.loads((ROOT/"cache/names.json").read_text())
FIELDS=["pctr","item_age_days","category","user_known","user_history_present","user_views_7d","user_item_views_7d",
        "user_logcat_views_7d","user_logcat_median_view_price_7d"]
COL={k:i for i,k in enumerate(FIELDS)}


def source(part):
    grp=np.load(ROOT/f"cache/g_{part}.npy",mmap_mode="r")
    day=np.load(ROOT/f"cache/day_{part}.npy",mmap_mode="r")
    n=len(grp)
    item=np.empty(n,dtype="S24")
    age=np.empty(n,dtype=np.float64)
    vals=np.empty((n,len(FIELDS)),dtype=np.float32)
    starts_seen=0
    before=""
    offset=0
    for df in pd.read_csv(ROOT/f"data/{part}.csv.gz",usecols=["item_id","search_id","day",*FIELDS],
                          dtype={"item_id":str,"search_id":str},chunksize=100000):
        stop=offset+len(df)
        sec=slice(offset,stop)
        if not df.item_id.str.fullmatch("[0-9a-f]{24}").all(): raise ValueError("Noncanonical raw item identity")
        item[sec]=np.asarray(df.item_id,dtype="S24")
        age[sec]=df.item_age_days
        vals[sec]=df[FIELDS].to_numpy(dtype=np.float32)
        sid=df.search_id.to_numpy()
        ch=np.r_[sid[0]!=before,sid[1:]!=sid[:-1]]
        np.testing.assert_array_equal(np.cumsum(ch)+starts_seen-1,grp[sec])
        np.testing.assert_array_equal(df.day,day[sec])
        starts_seen+=int(ch.sum())
        before=sid[-1];offset=stop
    assert offset==n
    return np.asarray(grp),np.asarray(day),item,age,vals


def streamed(item,age):
    # Independent chronology. Visited rows for a listing at equal age cannot become its past.
    ix=np.argsort(age,kind="stable")
    last={}
    prev=np.full(len(ix),-1,dtype=np.int32)
    size=np.zeros(len(ix),dtype=np.int32)
    for j in ix:
        key=item[j]
        curr=age[j]
        prior=last.get(key)
        if prior is None:
            last[key]=(curr,j,-1,1,0)
        else:
            prev_age,latest,prior_bucket,n_current,n_previous=prior
            if prev_age==curr:
                prev[j]=prior_bucket;size[j]=n_previous
                last[key]=(curr,j,prior_bucket,n_current+1,n_previous)
            else:
                prev[j]=latest;size[j]=n_current
                last[key]=(curr,j,latest,1,n_current)
    return prev,size


def different(a,b):
    return np.isfinite(a)&np.isfinite(b)&(a!=b)


def ratio(a,b):
    return float(a/b) if b else None


def audit_day(part,dnum,source_data):
    group,day,item,raw_age,signals=source_data
    rows=np.flatnonzero(day==dnum)
    g=group[rows];ag=raw_age[rows];s=signals[rows]
    start=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
    sizes=np.diff(np.r_[start,len(g)])
    q=np.repeat(np.arange(len(start)),sizes)
    age=s[:,COL["item_age_days"]].astype(float)
    vv=s[:,COL["user_views_7d"]]
    prev,nbucket=streamed(item[rows],age)
    ok=prev>=0
    lag=86400*(age-age[prev])
    ok &= (lag>0)&(lag<3600)&(vv==vv[prev])
    b=SimpleNamespace(starts=start,sizes=sizes,d=SimpleNamespace(name=part if part=="test" else str(dnum),rows=rows,group=g))
    full=np.load(ROOT/f"cache/X_{part}.npy",mmap_mode="r")[rows]
    for k in FIELDS: np.testing.assert_array_equal(full[:,NAMES.index(k)],s[:,COL[k]])
    official,mask,delta=previous(b,full)
    np.testing.assert_array_equal(ok,mask)
    np.testing.assert_array_equal(prev[ok],official[ok])
    np.testing.assert_array_equal(delta[ok],lag[ok])
    if not np.all((ag[ok]>ag[prev[ok]])&(g[ok]!=g[prev[ok]])): raise ValueError("A later/current showing was used")
    # Row-wise formulas independent of official function outputs.
    share=np.repeat(np.bincount(q,weights=ok,minlength=len(start))/sizes,sizes)
    scale_t=np.interp(lag,[0,10,30,45,600,1200,1800,3600],[.15,.22,.75,1,1,.65,.38,.12])
    scale_n=np.interp(share,[0,.1,.25,.5,.75,.9,1],[.65,.85,1,1,.76,.53,0])
    recent=np.where(ok,-.58*scale_t*scale_n,0.)
    factors=np.ones(len(g))
    i=np.flatnonzero(ok);p=prev[i]
    pctr=s[:,COL["pctr"]]
    change=np.abs(np.log((pctr[i].astype(float)+.001)/(pctr[p]+.001)))
    stability=np.interp(change,[0,.005,.03,.10,.25,.5],[1.28,1.22,1.,.72,.44,.28])
    typical=(sizes[q[i]]>=16)&(sizes[q[i]]<=35)&(sizes[q[p]]>=16)&(sizes[q[p]]<=35)
    factors[i]=np.where(s[i,COL["user_item_views_7d"]]>0,0.,1.)*stability*np.where(typical,1.,.5)*(1.+.18*ok[p])
    selective=recent*factors
    ca=correction(b,full,official,mask,delta)
    cb=additions(full,official,mask,ca)[2]
    np.testing.assert_allclose(ca,recent,rtol=0,atol=2e-15)
    np.testing.assert_allclose(cb,selective,rtol=0,atol=2e-15)
    # Demographic identity is unavailable. The same historical counts and medians for this exact
    # item and logical category should agree within a buyer-day, even if recency and pCTR change.
    cat_same=s[i,COL["category"]]==s[p,COL["category"]]
    reasons={}
    for c in ("user_known","user_history_present","user_item_views_7d","user_logcat_views_7d","user_logcat_median_view_price_7d"):
        reasons[c]=different(s[i,COL[c]],s[p,COL[c]])
        if c.startswith("user_logcat"): reasons[c]&=cat_same
    conflict=np.logical_or.reduce(list(reasons.values()))
    zero=vv[i]==0
    id_only=(vv[i]>0)&(s[i,COL["user_known"]]==1)&(s[p,COL["user_known"]]==1)
    pair=q[p].astype(np.int64)*len(start)+q[i]
    unique,inv=np.unique(pair,return_inverse=True)
    evidence=lambda flags:np.bincount(inv,weights=flags,minlength=len(unique))>0
    pair_con=evidence(conflict)
    pair_zero=evidence(zero)
    pair_hist=evidence(id_only)
    n_shared=np.bincount(inv)
    src=unique//len(start);dst=unique%len(start)
    graph=sparse.coo_matrix((np.ones(len(src),dtype=np.int8),(src,dst)),shape=(len(start),len(start)))
    count,cluster=connected_components(graph,directed=False)
    finite=np.isfinite(vv)
    observed=np.add.reduceat(finite,start,dtype=np.int64)
    vmin=np.minimum.reduceat(np.where(finite,vv,np.inf),start)
    vmax=np.maximum.reduceat(np.where(finite,vv,-np.inf),start)
    counter=np.where((observed>0)&(vmin==vmax),vmin,np.nan)
    qc=np.isfinite(counter)
    export={}
    if part=="test":
        v15=np.load(ROOT/"results_v15/metric/scores_test.npy",mmap_mode="r")[rows]
        for label,adj,file in [("V20",recent,"results_v20/recent/recent/scores.npy"),("V21",selective,"results_v21/fatigue/selective/scores.npy")]:
            actual=np.load(ROOT/file,mmap_mode="r")[rows]
            np.testing.assert_allclose(actual,v15+adj,rtol=0,atol=2e-15)
            export[label]=dict(rows=len(actual),max_abs_error=float(abs(actual-v15-adj).max()))
    _,ns=np.unique(counter[qc],return_counts=True)
    accidental=np.sum(ns.astype(np.int64)*(ns-1))//2
    _,npos=np.unique(counter[qc&(counter>0)],return_counts=True)
    den_pos=int((qc&(counter>0)).sum())
    qframe=pd.DataFrame(dict(query_index=g[start],day=int(dnum),component=cluster,views=counter,
                             has_repeat=np.bincount(q[i],minlength=len(start))>0,
                             ambiguous=np.bincount(q[i],weights=conflict,minlength=len(start))>0))
    stats=dict(day=int(dnum), comparison_to_saved_test_scores=export,
               queries_with_only_partial_view_counts=int(((observed>0)&(observed<sizes)).sum()),
               queries_with_nonconstant_finite_view_counts=int(((observed>0)&(vmin!=vmax)).sum()),
               queries_with_wholly_missing_view_counts=int((observed==0).sum()),rows=len(g),queries=len(start),valid_items=len(i),source_queries_with_repeat=int(qframe.has_repeat.sum()),
               future_or_same_time_in_raw=0,strict_prior_ambiguous_age_bucket=int((nbucket[i]>1).sum()),
               max_same_age_predecessor_multiplicity=int(nbucket[i].max(initial=0)),
               raw_max_difference_between_raw_and_float_lag_seconds=float(np.max(abs((ag[i]-ag[p])*86400-lag[i]),initial=0)),
               valid_rows_raw_lag_ge_hour=int((((ag[i]-ag[p])*86400)>=3600).sum()),
               nonzero_penalty_v20=int(np.count_nonzero(recent)),nonzero_penalty_v21=int(np.count_nonzero(selective)),
               max_abs_diff_v20=float(np.max(abs(ca-recent))),max_abs_diff_v21=float(np.max(abs(cb-selective))),
               row_history_disagreements={c:int(v.sum()) for c,v in reasons.items()},matched_row_conflicts=int(conflict.sum()),
               linked_query_pairs=len(unique),pairs_conflicting_histories=int(pair_con.sum()),fraction_pairs_conflicting=ratio(pair_con.sum(),len(unique)),
               pairs_with_zero_counter=int(pair_zero.sum()),pairs_zero_history_consistent=int((pair_zero&~pair_con).sum()),
               pairs_positive_known_counter=int(pair_hist.sum()),pairs_positive_known_conflicting=int((pair_hist&pair_con).sum()),
               pairs_only_one_shared_matched_row=int((n_shared==1).sum()),pairs_one_row_and_conflict=int(((n_shared==1)&pair_con).sum()),
               n_queries_with_any_history_conflict=int(qframe.ambiguous.sum()),
               n_query_counters_observed=int(qc.sum()),all_query_pairs_same_day_equal_views=int(accidental),
               random_within_day_equality_probability=ratio(accidental,int(qc.sum())*(int(qc.sum())-1)//2),
               positive_only_pair_equality_probability=ratio(int(np.sum(npos.astype(np.int64)*(npos-1))//2),den_pos*(den_pos-1)//2),
               clusters=int(count),largest_cluster=int(np.bincount(cluster).max()))
    return stats,qframe


def cluster_ci(data,col,clustering):
    x=data[col].to_numpy(); mu=float(x.mean())
    ids=pd.factorize(pd.MultiIndex.from_frame(data[clustering]),sort=False)[0]
    totals=np.bincount(ids,weights=x-mu)
    counts=np.bincount(ids);nc=len(counts);n=len(x)
    se=np.sqrt(nc/(nc-1)*np.square(totals).sum())/n if nc>1 else np.nan
    radius=float(student_t.ppf(.975,nc-1)*se) if nc>1 else None
    return dict(n=n,mean=mu,clusters=nc,largest=int(counts.max()),effective_clusters=float(n*n/np.dot(counts.astype(float),counts)),
                ci95=[mu-radius,mu+radius] if radius is not None else None)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    all_clusters=[]
    stats={}
    for part in ("train","test"):
        data=source(part);days=np.unique(data[1])
        stats[part]=[]
        for day in days:
            report,frame=audit_day(part,day,data);stats[part].append(report)
            if part=="train": all_clusters.append(frame)
            print(part,day,report["valid_items"],report["linked_query_pairs"],report["pairs_conflicting_histories"],flush=True)
        del data;gc.collect()
    cluster=pd.concat(all_clusters,ignore_index=True)
    v21=pd.read_csv(ROOT/"results_v21/fatigue/per_query.csv.gz",usecols=["day","query_index","v15","selective"])
    v20=pd.read_csv(ROOT/"results_v20/recent/per_query.csv.gz",usecols=["day","query_index","recent"])
    x=cluster.merge(v21,on=["day","query_index"],validate="one_to_one").merge(v20,on=["day","query_index"],validate="one_to_one")
    if len(x)!=31292: raise ValueError("Incomplete eligible-query graph")
    x["v20_v15"]=x.recent-x.v15
    x["v21_v15"]=x.selective-x.v15
    x["v21_v20"]=x.selective-x.recent
    x["views"]=x.views.fillna(-999)
    ci={};subsets={"all":x,"late":x[x.day>=3],"forward":x[x.day>=1],**{f"day{d}":s for d,s in x.groupby("day")}}
    for name,s in subsets.items():
        ci[name]={c:{label:cluster_ci(s,c,by) for label,by in {
            "repeat_link_components":["day","component"],"same_any_views_count":["day","views"],"day":["day"]}.items()}
                  for c in ("v20_v15","v21_v15","v21_v20")}
    (OUT/"report.json").write_text(json.dumps(dict(by_day=stats,cluster_ci=ci),indent=2,allow_nan=False)+"\n")
    x[["day","query_index","component","has_repeat","ambiguous","v20_v15","v21_v15","v21_v20"]].to_csv(OUT/"clusters.csv.gz",index=False,float_format="%.17g")


if __name__=="__main__":
    main()
