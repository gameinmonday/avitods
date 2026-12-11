"""Infer omitted intent terms from an earlier related search and prices of same-term peers."""
import json
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from v19.bench import ROOT, array, details, digest, frame, reference, write
from v20.recent import previous
from v28.common import Boundary, restore
from v30.fresh import signals as fresh

OUT = ROOT / "results_v31/intent"
SPEC = {
    "primary":"intent",
    "sources":"Add only words absent in the current query. One strictly earlier related search may restate an omitted modifier. Other titles sharing a discriminating modifier may agree with the user's preceding category price history. Counts and averages exclude the candidate itself.",
    "clock":"Same item and calendar day, positive identical user_views_7d, identical logical-category view count and previous views of item. Require at least two shared listings with elapsed times agreeing within 20 seconds. Select most recent coherent source, 2 to 1800 seconds old. Require shared query word or ≥1/3 candidate overlap. Search links are proxies, not observed buyer identities.",
    "lexical":"Normalize accents/case and Russian words 6+ chars by first five letters. Keep maximum 12 unique title and 8 query tokens. Word IDs are arbitrary equality keys, no frequency-based vocabulary selection.",
    "kernel":"Other items' closeness to their own observed category budgets, shrink by prior history count/recency, max with actual past view evidence. Center within search. Estimate each extra term's effect from other occurrences with three prior observations; average terms weighted by local inverse frequency, restrict to terms occurring in 3+ but <=75% of candidates.",
    "scale":{"peer_budget":.23,"prior_query":.14},
    "gating":"Single candidate; require positive early, D3/D4 and shifted pooled/late, and >=3/5 D3 folds. Prior and peer-only NDCGs are diagnostic.",
}
TOKEN=re.compile(r"[а-яa-z0-9]+")
RUSSIAN=re.compile(r"^[а-я]+$")
STOP=set("в во к ко и а или на с со у от из за для по под без не как при до над мой моя ваши новый новая новые новое продам продажа бу авито шт штуки купить цена продажу".split())

def encode_raw(part):
    """Write word identifiers in raw candidate order. Each call has its own vocabulary."""
    OUT.mkdir(parents=True,exist_ok=True)
    group=np.load(ROOT/f"cache/g_{part}.npy",mmap_mode="r")
    names=[OUT/f"{part}_{kind}.npy" for kind in ("modifiers","query")]
    temp=[f.with_suffix(".partial.npy") for f in names]
    titles=np.lib.format.open_memmap(temp[0],mode="w+",shape=(len(group),12),dtype="int32")
    queries=np.lib.format.open_memmap(temp[1],mode="w+",shape=(int(group[-1])+1,8),dtype="int32")
    vocab={}
    @lru_cache(maxsize=130000)
    def tokens(value):
        words=[]
        for t in TOKEN.findall(value.casefold().replace("ё","е")):
            if len(t)<2 or t in STOP:continue
            key=t[:5] if len(t)>=6 and RUSSIAN.fullmatch(t) else t
            i=vocab.setdefault(key,len(vocab)+1)
            if i not in words:words.append(i)
            if len(words)==20:break
        return tuple(words)
    at=0; conflict=set()
    last_id=-1;last_q=()
    for df in pd.read_csv(ROOT/f"data/{part}.csv.gz",usecols=["title","query","price"],keep_default_na=False,chunksize=90000):
        n=len(df)
        pos=group[at:at+n]; grid=np.zeros((n,12),dtype="int32")
        for i,(q,t,g) in enumerate(zip(df["query"],df.title,pos)):
            qw=tokens(q)[:8]
            if g!=last_id:
                queries[g,:len(qw)]=qw;last_id=g;last_q=qw
            elif qw!=last_q:conflict.add(int(g))
            tw=[w for w in tokens(t) if w not in qw][:12]
            grid[i,:len(tw)]=tw
        titles[at:at+n]=grid
        at+=n
    if at!=len(group):raise ValueError("Raw item row count differs from the feature store")
    if conflict:queries[list(conflict)]=0
    titles.flush();queries.flush();del titles,queries
    for t,d in zip(temp,names):t.replace(d)

def linked_context(b,a,queries):
    """Map each current query to the latest admissible preceding query or -1."""
    local=np.repeat(np.arange(len(b.starts),dtype=np.int32),b.sizes)
    source=np.full(len(b.starts),-1,dtype=np.int32)
    trust=np.zeros(len(source))
    prev,ok,elapsed=previous(b,a)
    ok &= (elapsed>=2)&(elapsed<=1800)&(a[:,7]>0)&(a[:,8]==a[prev,8])&(a[:,9]==a[prev,9])
    i=np.flatnonzero(ok)
    if not len(i):return source,trust
    p=prev[i]
    order=np.lexsort((local[p],local[i]))
    cur,earlier,dt=local[i[order]],local[p[order]],elapsed[i[order]]
    start=np.r_[0,np.flatnonzero((cur[1:]!=cur[:-1])|(earlier[1:]!=earlier[:-1]))+1]
    count=np.diff(np.r_[start,len(cur)])
    lo=np.minimum.reduceat(dt,start);hi=np.maximum.reduceat(dt,start)
    cur,earlier=cur[start],earlier[start]
    valid=(count>=2)&(hi-lo<=20)
    if not np.any(valid):return source,trust
    cur,earlier,hi,count=cur[valid],earlier[valid],hi[valid],count[valid]
    old,new=queries[b.d.group[b.starts[earlier]]],queries[b.d.group[b.starts[cur]]]
    common=((old[:,:,None]==new[:,None,:])&(old[:,:,None]>0)).any(axis=(1,2))
    ratio=count/np.minimum(b.sizes[cur],b.sizes[earlier])
    yes=(common|(ratio>=1/3))&np.any(old,axis=1)&np.any(new,axis=1)
    cur,earlier,hi,count,ratio=(v[yes] for v in [cur,earlier,hi,count,ratio])
    if not len(cur):return source,trust
    order=np.lexsort((earlier,-count,hi,cur))
    chosen=order[np.r_[True,np.diff(cur[order])!=0]]
    dest=cur[chosen]
    source[dest]=b.d.group[b.starts[earlier[chosen]]]
    trust[dest]=(count[chosen]/(count[chosen]+2))*(1/(1+hi[chosen]/900))
    return source,trust

def corrections(b,a):
    """Return aligned residuals for b; no targets, fitted parameters or posterior labels."""
    part="test" if b.d.name=="test" else "train"
    if not (OUT/f"{part}_modifiers.npy").exists():encode_raw(part)
    mods=np.load(OUT/f"{part}_modifiers.npy",mmap_mode="r")[b.d.rows]
    queries=np.load(OUT/f"{part}_query.npy",mmap_mode="r")
    src,trust=linked_context(b,a,queries)
    local=np.repeat(np.arange(len(b.starts),dtype=np.int32),b.sizes)
    row,col=np.nonzero(mods)
    token=mods[row,col]
    key=(local[row].astype(np.int64)<<32)+token
    unique,term,count=np.unique(key,return_inverse=True,return_counts=True)
    q=(unique>>32).astype(int)
    n=len(a);nt=len(unique)
    sizes=b.sizes[q]
    keep=(count>=2)&(count<=.75*sizes)
    # No user identifiers are inferred from budgets. Each peer's historical budget
    # comes from the raw features available at its own impression.
    budget=a[:,14]
    hist=np.nan_to_num(a[:,9],nan=0.)
    rec=np.nan_to_num(a[:,12],nan=72.)
    conf=np.where(np.isfinite(budget),hist/(hist+3)/(1+rec/168),0.)
    hits=np.nan_to_num(a[:,8],nan=0.)>0
    conf=np.where(hits,1.,conf)
    y=np.where(hits,1.,np.exp(-np.abs(np.nan_to_num(budget,nan=40.))/.70))
    gy=np.add.reduceat(conf*y,b.starts);gw=np.add.reduceat(conf,b.starts)
    groupmean=np.divide(gy,gw,out=np.zeros_like(gy),where=gw>0)
    tw=np.bincount(term,weights=conf[row],minlength=nt)
    ty=np.bincount(term,weights=(conf*y)[row],minlength=nt)
    # Leave the row out of BOTH the term statistic and the group reference.
    rest=gw[local]-conf
    prior=np.divide(gy[local]-conf*y,rest,out=groupmean[local].copy(),where=rest>1e-5)
    w=tw[term]-conf[row]
    residual=(ty[term]-conf[row]*y[row]-w*prior[row])/(3+w)
    importance=np.log((sizes+1)/(count+1))
    use=keep[term]&(count[term]>=3)&(w>.1)
    w0=importance[term]*use
    num=np.bincount(row,weights=w0*residual,minlength=n)
    den=np.bincount(row,weights=w0,minlength=n)
    peer=.23*num/np.maximum(den,1.)
    # Count distinctive earlier query words that the title retained.
    old=np.zeros((len(src),queries.shape[1]),dtype=np.int32)
    linked=src>=0;old[linked]=queries[src[linked]]
    active=keep&linked[q];known=np.zeros(nt,dtype=bool);word=(unique&0xffffffff)
    for j in range(old.shape[1]):
        known[active]|=old[q[active],j]==word[active]
    num=np.bincount(row,weights=known[term].astype(float),minlength=n)
    last=.14*trust[local]*np.minimum(num,1.)
    return peer,last

def main():
    spec={**SPEC,"source_sha256":digest(ROOT/"v31/intent.py")}
    if (OUT/"design.json").is_file() and json.loads((OUT/"design.json").read_text())!=spec:raise ValueError("Different frozen design")
    write(OUT/"design.json",spec)
    encode_raw("train")
    ref=reference()
    old=pd.read_csv(ROOT/"results_v30/fresh/per_query.csv.gz",usecols=["query_index","fresh"],float_precision="round_trip").set_index("query_index")
    per=[];coverage={}
    for day in range(5):
        b=Boundary(day,labels=True);a=array(b)
        v=restore(b)[0]+fresh(a)["fresh"]
        peer,earlier=corrections(b,a)
        f=frame(b,dict(v30=v,peer=v+peer,earlier=v+earlier,intent=v+peer+earlier),ref)
        np.testing.assert_allclose(f.v30,old.loc[f.query_index,"fresh"],rtol=0,atol=2e-15)
        for k,s in [("peer",peer),("earlier",earlier),("intent",peer+earlier)]:
            span=np.maximum.reduceat(s,b.starts)-np.minimum.reduceat(s,b.starts)
            f["active_"+k]=pd.Series(span>1e-8,index=b.d.group[b.starts]).loc[f.query_index].to_numpy()
        coverage[str(day)]={n:int(f["active_"+n].sum()) for n in ("peer","earlier","intent")}
        per.append(f)
        print(day,len(f),coverage[str(day)],(f.intent-f.v30).mean(),flush=True)
        del b,a
    f=pd.concat(per,ignore_index=True)
    f.to_csv(OUT/"per_query.csv.gz",index=False,float_format="%.17g")
    results={}
    for n in ("intent","peer","earlier"):
        z=f.drop(columns="v15").rename(columns={"v30":"v15",n:"candidate"})
        results[n]=json.loads(json.dumps(details(z)).replace("v15","v30"))
    write(OUT/"paired.json",results)
    r=results["intent"]
    passed=(r["early"]["vs_v30"]["mean"]>0 and min(r["days"][str(d)]["vs_v30"]["mean"] for d in (3,4))>0 and r["fold_wins"]>=3 and min(r[w]["weighted_vs_v30"]["mean"] for w in ("all","late"))>0)
    write(OUT/"decision.json",dict(qualified=passed,coverage=coverage))
    print("pooled",r["all"]["vs_v30"],"shift",r["all"]["weighted_vs_v30"],"late",r["late"]["vs_v30"],"late_shift",r["late"]["weighted_vs_v30"],"qualified",passed,flush=True)

if __name__=="__main__":main()
