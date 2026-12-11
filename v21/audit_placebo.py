"""Shuffle buyer-wide count between comparable whole searches and retain real prior shared-item exposures."""
import json
from pathlib import Path
import sys
import numpy as np
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results_v21/audit"
sys.path.insert(0,str(ROOT))
from v20.recent import previous
from v21.audit_repeats import NAMES


def placebo(part,daynum):
    days=np.load(ROOT/f"cache/day_{part}.npy",mmap_mode="r")
    rows=np.flatnonzero(days==daynum)
    g=np.load(ROOT/f"cache/g_{part}.npy",mmap_mode="r")[rows]
    a=np.load(ROOT/f"cache/X_{part}.npy",mmap_mode="r")[rows]
    starts=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
    sizes=np.diff(np.r_[starts,len(g)])
    q=np.repeat(np.arange(len(starts)),sizes)
    b=SimpleNamespace(starts=starts,sizes=sizes,d=SimpleNamespace(group=g,rows=rows,name=part if part=="test" else str(daynum)))
    prev,actual,delta=previous(b,a)
    # Impose an equal counter artificially to enumerate every chronological exposure opportunity.
    v=a[:,NAMES.index("user_views_7d")].copy()
    a[:,NAMES.index("user_views_7d")]=0.
    _,possible,_=previous(b,a)
    vmin=np.minimum.reduceat(np.where(np.isfinite(v),v,np.inf),starts)
    vmax=np.maximum.reduceat(np.where(np.isfinite(v),v,-np.inf),starts)
    coherent=(vmin==vmax)&np.isfinite(vmin)
    cand=possible&np.isfinite(v)&np.isfinite(v[prev])&coherent[q]&coherent[q[prev]]
    n=len(starts)
    qi=np.unique(q[prev[cand]].astype(np.int64)*n+q[cand]);s,t=qi//n,qi%n
    agreed=vmin[s]==vmin[t]
    qi_actual=np.unique(q[prev[actual&cand]].astype(np.int64)*n+q[actual&cand])
    np.testing.assert_array_equal(qi[agreed],qi_actual)
    first=[]
    for col in ("category","user_known","user_history_present"):
        x=a[:,NAMES.index(col)]
        xs=np.maximum.reduceat(np.where(np.isfinite(x),x,-1.),starts)
        first.append(xs.astype(int))
    ctrl={}
    for k in (1,3):
        ix=np.flatnonzero(coherent)
        strata=np.unique(np.column_stack(first[:k])[ix],axis=0,return_inverse=True)[1]
        sorted_ix=ix[np.argsort(strata,kind="stable")]
        bounds=np.cumsum(np.bincount(strata))[:-1]
        groups=np.split(sorted_ix,bounds)
        rng=np.random.default_rng(81471+int(daynum))
        trials=[]
        for _ in range(64):
            perm=vmin.copy()
            for group in groups:
                if len(group)>1:
                    perm[group]=rng.permutation(vmin[group])
            trials.append(int((perm[s]==perm[t]).sum()))
        ctrl["same_day_category"+("_known_history" if k==3 else "")]=dict(replicas=len(trials),mean=float(np.mean(trials)),
               simulated_interval_95=np.quantile(trials,[.025,.975]).tolist(),permutation_draws=trials)
    return dict(day=int(daynum),candidate_query_pairs=len(qi),matched_query_pairs=int(agreed.sum()),controls=ctrl)


def main():
    report={}
    for part in ("train","test"):
        day=np.load(ROOT/f"cache/day_{part}.npy",mmap_mode="r")
        report[part]=[placebo(part,d) for d in np.unique(day)]
    (OUT/"placebo.json").write_text(json.dumps(report,indent=2)+"\n")
    for p,rows in report.items():
        print(p,'pairs',sum(r['candidate_query_pairs'] for r in rows),'observed',sum(r['matched_query_pairs'] for r in rows),
              {k:sum(r['controls'][k]['mean'] for r in rows) for k in rows[0]['controls']})
if __name__=="__main__":
    main()
