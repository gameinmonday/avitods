"""Transport a repeat-slate difference in pCTR price sensitivity to newly retrieved offers."""
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from evaluate import group_starts
from v9.history_shift import keys
from v19.bench import ROOT, write
from v72.category import baseline
from v81.window import changes
from v82.protect import evaluate

OUT = ROOT / "results_v100/tilt"
NAME = "matched_price_tilt"
SPEC = dict(primary=NAME, anchor="V81 two_days",
    hypothesis="A buyer's relative price sensitivity can change between two displays of the identical phrase. "
               "Compare the same unchanged-price offers in both displays to control for assortment and item identity, "
               "then transfer the inferred price tilt to previously absent offers.",
    match="One calendar date and exact raw query text and category. For each item, inspect its previous 12 occurrences "
          "in order of listing age. Same positive price, time interval 20s to 8h, at least 5 shared items "
          "with elapsed times spanning <=30s. Pick one prior display with greatest support, then smallest time gap. "
          "Anonymized locations or view counts may coincide and do not establish buyer identity.",
    estimator="Across price-stable common items, regress the change in clipped pCTR log odds on centered log price "
              "and centered prior log odds. Both covariates trimmed to +/-1.5 then recentered. Include intercept; "
              "ridge 1.5 and 0.25 for price and old-score slope. Require sd(log price)>=0.30, multiply by n/(n+6).",
    scoring="Current V81 plus 0.50 times the inferred slope times the offer's difference from the common geometric "
            "mean price, limited to the observed common log-price range and +/-1.5, final cap +/-0.15. "
            "Only unviewed offers absent by item ID from the entire prior display can receive an edit.",
    chronology="No action labels or learned upstream scores in features. Each score uses only this same-day "
               "target slate and a corroborated strictly earlier display. No later test date needed.",
    gate="Positive early, D3 with >=3/5 parts, D4, and pooled/late both raw and V11 weighted versus V81. "
         "Print test feature coverage and extra coverage where source location differs; no release.")


def edges(g, item, phrase, a):
    age, price, cat = a[:,2], a[:,1], a[:,3]
    order = np.lexsort((g, age, item, phrase, cat))
    past, now = [], []
    for lag in range(1, min(len(g), 13)):
        s, t = order[:-lag], order[lag:]
        dt = (age[t].astype(float) - age[s]) * 86400.
        good = ((item[t] == item[s]) & (phrase[t] == phrase[s]) & (cat[t] == cat[s]) & (g[t] != g[s])
                & (dt >= 20.) & (dt <= 8*3600.) & (price[t] > 0) & (price[t] == price[s])
                & np.isfinite(a[t,0]) & np.isfinite(a[s,0]))
        past.append(s[good])
        now.append(t[good])
    if not past:
        return np.array([],dtype=int), np.array([],dtype=int)
    return np.concatenate(past), np.concatenate(now)


def infer(group, item, phrase, a):
    starts = group_starts(group)
    sizes = np.diff(np.r_[starts,len(group)])
    g = np.repeat(np.arange(len(starts),dtype=np.int32),sizes)
    n_query = len(starts)
    shift = np.zeros(len(group),np.float64)
    stats = dict(rows=len(group),queries=n_query,matched_queries=0,other_location=0,other_view_count=0,
                 priced_unseen_new=0,changed_items=0,changed_queries=0,mean_abs_slope=0.,max_abs_change=0.)
    s,t = edges(g,item,phrase,a)
    if not len(t):return shift,stats
    key = g[t].astype(np.int64)*n_query + g[s]
    sort = np.argsort(key,kind="stable")
    s,t,key = s[sort],t[sort],key[sort]
    begin = group_starts(key)
    n = np.diff(np.r_[begin,len(key)])
    dt = (a[t,2].astype(float)-a[s,2])*86400.
    lo, hi = np.minimum.reduceat(dt,begin),np.maximum.reduceat(dt,begin)
    enough = np.flatnonzero((n>=5)&(hi-lo<=30.))
    if not len(enough):return shift,stats
    dst, src = g[t[begin]], g[s[begin]]
    preference = enough[np.lexsort((src[enough],lo[enough],-n[enough],dst[enough]))]
    chosen = preference[np.r_[True,np.diff(dst[preference])!=0]]
    mask = np.zeros(len(n),bool);mask[chosen] = True
    keep = np.repeat(mask,n)
    s,t = s[keep],t[keep]
    dst,src,n = dst[mask],src[mask],n[mask]
    begin = np.cumsum(n)-n

    def mean(x):
        return np.add.reduceat(x,begin)/n

    def center(x):
        return x-np.repeat(mean(x),n)

    def logit(rows):
        p = np.clip(a[rows,0].astype(float),.0001,.9999)
        return np.log(p)-np.log1p(-p)

    p = np.log(a[t,1].astype(float))
    mid = mean(p)
    xc = center(p)
    varied = mean(xc**2)>=.30**2
    x = center(np.clip(xc,-1.5,1.5))
    prior = logit(s)
    z = center(np.clip(center(prior),-1.5,1.5))
    y = center(logit(t)-prior)
    xx = mean(x*x)*n+1.5
    zz = mean(z*z)*n+.25
    xz = mean(x*z)*n
    xy = mean(x*y)*n
    zy = mean(z*y)*n
    beta = ((xy-xz*zy/zz)/(xx-xz*xz/zz))*n/(n+6.)
    if not np.all(np.isfinite(beta)):raise ValueError("Invalid paired slope")
    dst,src,mid,beta = (v[varied] for v in (dst,src,mid,beta))
    low,high = np.minimum.reduceat(p,begin)[varied],np.maximum.reduceat(p,begin)[varied]
    if not len(dst):return shift,stats
    stats.update(matched_queries=len(dst),other_location=int((a[starts[dst],4]!=a[starts[src],4]).sum()),
                 other_view_count=int((a[starts[dst],7]!=a[starts[src],7]).sum()),mean_abs_slope=float(abs(beta).mean()))
    chosen_for_query=np.full(n_query,-1,np.int32);chosen_for_query[dst]=np.arange(len(dst))
    idx=np.flatnonzero((chosen_for_query[g]>=0)&(a[:,8]==0)&(a[:,1]>0)&np.isfinite(a[:,1]))
    bucket=chosen_for_query[g[idx]]
    # Verify absence from every source item, including items outside the candidate edges.
    _,code=np.unique(item,return_inverse=True); stride=int(code.max())+1
    observed=np.sort(g.astype(np.int64)*stride+code)
    source_key=src[bucket].astype(np.int64)*stride+code[idx]
    present=observed[np.searchsorted(observed,source_key).clip(max=len(observed)-1)]==source_key
    idx,bucket=idx[~present],bucket[~present]
    price=np.log(a[idx,1].astype(float))
    deviation=np.clip(np.clip(price,low[bucket],high[bucket])-mid[bucket],-1.5,1.5)
    shift[idx]=np.clip(.50*beta[bucket]*deviation,-.15,.15)
    changed=abs(shift)>1.e-12
    stats.update(priced_unseen_new=len(idx),changed_items=int(changed.sum()),changed_queries=int(np.unique(g[changed]).size),
                 max_abs_change=float(abs(shift).max()))
    return shift,stats


def source(part):
    return keys(part), np.load(ROOT/f"nn_cache/{part}_query.npy",mmap_mode="r")


def variants(b,a,base,v):
    v67,_=baseline(b,a,base,v)
    v81=v67+changes(b.d.group,a)[0]["two_days"]
    item,phrase=source("train")
    shift,stats=infer(b.d.group,item[b.d.rows],phrase[b.d.rows],a)
    write(OUT/f"coverage_{b.d.name}.json",stats)
    print(b.d.name,stats,flush=True)
    return dict(v67=v67,v81=v81,matched_price_tilt=v81+shift)


def coverage_test():
    item,phrase=source("test")
    load=lambda what:np.load(ROOT/f"cache/{what}_test.npy",mmap_mode="r")
    a,g,day=(load(key) for key in ("X","g","day"))
    report={}
    for d in np.unique(day):
        idx=np.flatnonzero(day==d)
        _,report[str(d)]=infer(g[idx],item[idx],phrase[idx],a[idx])
    write(OUT/"coverage_test.json",report)


def check():
    # The old score slope can change uniformly without creating a price effect when old scores are constant.
    g=np.repeat([0,1],10)
    item=np.r_[np.arange(10),np.arange(1,11)]
    x=np.zeros((20,15),float);x[:,0]=.2;x[:,1]=10*2.**(item/2);x[:,2]=10.
    x[10:,2]+=.01
    shift,_=infer(g,item,np.zeros(20),x);assert not shift.any()
    p=np.log(x[10:,1]);x[10:,0]=1/(1+np.exp(1.5-.5*(p-p.mean())))
    shift,stats=infer(g,item,np.zeros(20),x)
    assert stats["matched_queries"]==1 and np.count_nonzero(shift)==1 and shift[-1]>0
    x[10:,2]=10.;shift,_=infer(g,item,np.zeros(20),x);assert not shift.any()


if __name__=="__main__":
    check()
    coverage_test()
    evaluate("v100/tilt.py",SPEC,variants,OUT,[NAME])
