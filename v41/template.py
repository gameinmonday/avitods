"""Cross-date inventory templates from other item IDs, not repeated impressions."""
import json
import re

import numpy as np
import pandas as pd

from v19.bench import ROOT,details,digest,frame,reference,write
from v40.implicit import Boundary,compare39,sample39,variants as implicit
from v9.history_shift import keys

OUT=ROOT/"results_v41/title"
SPEC={
    "primary":"serial","base":"V40","history_days":{"0":[],"1":[0],"2":[0,1],"3":[0,1,2],"4":[0,1,2],"test":[0,1,2,3,4]},
    "representation":"Lowercase normalized ordered words. Require >=5 tokens and 2 lexical anchors. Compare exact title, numeric/SKU-masked full signature, and first/last four tokens of titles with >=6. For any inexact signature, subtract all copies of the same full title. Exclude previous observations of the same item from every count. One current snapshot per unique category/item, latest available day.",
    "main":"A template is unusual if multiple other listings use it in the same location and its local share exceeds that location's category-specific baseline. Stronger evidence when the inferred posting time aligns within the same or neighboring 2-day buckets (from day-age). Primary local-only penalty of .045, maximum -.22 when a batch is corroborated. Reduce penalty by 65% on items previously viewed by this user.",
    "controls":"location_only ignores posting cohorts; global ignores geography and cohort; exact_only requires only identical long titles.",
    "gate":"Empty archive day0; positive D1+D2 pooled, D3 and D4 positive, at least 3/5 positive D3 parts, positive shifted late and pooled vs V40. All reports also relative to V39.",
}
TOKEN=re.compile(r"[а-яa-z0-9]+")
DIGIT=re.compile(r"[0-9]")
SEED=np.uint64(0x9e3779b97f4a7c15)
CONST=np.uint64(0xbf58476d1ce4e5b9)

def signatures(value):
    w=TOKEN.findall(value.lower().replace("ё","е"))
    if len(w)<5 or sum(len(t)>=3 and not DIGIT.search(t) for t in w)<2:return ("",)*4
    exact=" ".join(w)
    masked=["#" if DIGIT.search(t) else t for t in w]
    variable=" ".join(masked) if masked!=w and sum(t!="#" for t in masked)>=3 else ""
    first=" ".join(w[:4]) if len(w)>=6 else ""
    last=" ".join(w[-4:]) if len(w)>=6 else ""
    return exact,variable,first,last

def build_keys(part):
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/f"signatures_{part}.npy";tmp=p.with_suffix(".partial.npy")
    n=len(np.load(ROOT/f"cache/g_{part}.npy",mmap_mode="r"))
    output=np.lib.format.open_memmap(tmp,mode="w+",shape=(n,4),dtype="uint64")
    at=0
    for batch in pd.read_csv(ROOT/f"data/{part}.csv.gz",usecols=["title"],keep_default_na=False,chunksize=100000):
        codes,t=pd.factorize(batch.title,sort=False)
        rows=[signatures(text) for text in t]
        for j,texts in enumerate(zip(*rows)):
            values=pd.Series(texts,dtype=object)
            hashed=pd.util.hash_pandas_object(values,index=False).to_numpy().copy()
            hashed[values.to_numpy()==""]=0
            output[at:at+len(batch),j]=hashed[codes]
        at+=len(batch)
    if at!=n:raise ValueError("Raw rows missing")
    output.flush();del output;tmp.replace(p)

def combine(x,y):
    # Bijective integer mixer of y at a fixed x, with 64-bit overflow by design.
    z=np.asarray(y,dtype=np.uint64)+SEED
    z=(z^(z>>np.uint64(30)))*CONST
    z=(z^(z>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    return np.asarray(x,dtype=np.uint64)^(z^(z>>np.uint64(31)))

class Counts:
    def __init__(self,value):
        self.v,self.c=np.unique(value,return_counts=True)
    def get(self,key):
        if not len(self.v):return np.zeros(len(key))
        i=np.searchsorted(self.v,key).clip(max=len(self.v)-1)
        return np.where(self.v[i]==key,self.c[i],0).astype(np.float32)

def observations(part):
    if not (OUT/f"signatures_{part}.npy").is_file():build_keys(part)
    a=np.load(ROOT/f"cache/X_{part}.npy",mmap_mode="r")
    day=np.load(ROOT/f"cache/day_{part}.npy",mmap_mode="r")
    cat=a[:,3].astype(np.int32);loc=a[:,4].astype(np.int32)
    item=combine(keys(part),cat)
    # Round by two-day periods because search time within a calendar date is unknown.
    epoch=np.floor((day.astype(float)-a[:,2])/2).astype(np.int32)
    return dict(sig=np.load(OUT/f"signatures_{part}.npy",mmap_mode="r"),item=item,cat=cat,loc=loc,
                epoch=epoch,day=day,seen=a[:,8]>0)

def take(data,idx):
    return {k:v[idx] for k,v in data.items()}

def distinct(history,days):
    # Choose the latest available title snapshot once per category/listing ID.
    order=np.concatenate([np.flatnonzero(history["day"]==d) for d in sorted(days,reverse=True)])
    _,i=np.unique(history["item"][order],return_index=True)
    return take(history,order[i])

def family(a,b,j,self_id,idx):
    """Global, local and posting-cohort counts of other item IDs."""
    sg=combine(a["sig"][:,j],a["cat"]);tg=combine(b["sig"][:,j],b["cat"])
    sl=combine(sg,a["loc"]);tl=combine(tg,b["loc"])
    sa=combine(sl,a["epoch"])
    eligible=a["sig"][:,j]!=0
    by_epoch=Counts(sa[eligible])
    same=self_id&(a["sig"][idx,j]==b["sig"][:,j])
    local_same=same&(a["loc"][idx]==b["loc"])
    glob=Counts(sg[eligible]).get(tg)-same
    local=Counts(sl[eligible]).get(tl)-local_same
    batch=np.zeros(len(tg),dtype=np.float32)
    for offset,weight in [(0,1.),(-1,.65),(1,.65)]:
        te=b["epoch"]+offset
        r=by_epoch.get(combine(tl,te))-(local_same&(a["epoch"][idx]==te))
        batch+=weight*r
    ok=b["sig"][:,j]!=0
    return np.stack([glob,local,batch],axis=1)*ok[:,None]

def evaluate_archive(h,t):
    n=len(t["cat"]);out=np.zeros((n,4),dtype=np.float32)
    active=np.flatnonzero(t["sig"][:,0]!=0)
    if not len(active):return out
    t=take(t,active)
    idx=np.searchsorted(h["item"],t["item"]).clip(max=len(h["item"])-1)
    self_id=h["item"][idx]==t["item"]
    # h is sorted by category/item identity in distinct(). Categories/locations
    # use ALL earlier listings as the base rate, including short natural titles.
    total=Counts(h["cat"]).get(t["cat"])-self_id
    share=(Counts(combine(h["cat"],h["loc"])).get(combine(t["cat"],t["loc"]))
           -(self_id&(h["loc"][idx]==t["loc"])))/np.maximum(total,1)
    best=np.zeros(len(active));local_best=best.copy();global_best=best.copy()
    exact_strength=best.copy();exact=None
    for j in range(4):
        c=family(h,t,j,self_id,idx)
        if j==0:exact=c.copy()
        else:
            # Current exact-title matches are necessarily in this signature if active.
            c=np.maximum(0,c-exact)
        g,l,cohort=c.T
        support=1-np.exp(-np.maximum(l-1,0)/3)
        concentration=(l+5*share)/(g+5)
        geo=np.sqrt(np.clip((concentration-.12)/.53,0,1)*np.clip((concentration-share-.04)/.46,0,1))
        local_strength=support*geo
        batch_strength=1-np.exp(-np.maximum(cohort-1,0)/2)
        reliability=(1.,1.,.8,.8)[j]
        val=reliability*local_strength*(.045+.175*batch_strength)
        best=np.maximum(best,val)
        local_best=np.maximum(local_best,reliability*.13*local_strength)
        global_best=np.maximum(global_best,reliability*.11*(1-np.exp(-np.maximum(g-2,0)/5)))
        if j==0:exact_strength=val
    damp=np.where(t["seen"],.35,1.)
    out[active]=-np.column_stack([best,local_best,global_best,exact_strength])*damp[:,None]
    return out

def build(part):
    h=observations("train");t=h if part=="train" else observations("test")
    path=OUT/f"corrections_{part}.npy";tmp=path.with_suffix(".partial.npy")
    out=np.lib.format.open_memmap(tmp,mode="w+",shape=(len(t["item"]),4),dtype=np.float32)
    last=None;snap=None
    for day in (range(5) if part=="train" else ["test"]):
        sel=np.arange(len(t["item"])) if day=="test" else np.flatnonzero(t["day"]==day)
        dates=SPEC["history_days"][str(day)]
        if not dates:
            out[sel]=0;continue
        if last!=dates:snap=distinct(h,dates);last=dates
        out[sel]=evaluate_archive(snap,take(t,sel))
        print("signals",day,len(sel),int((out[sel,0]<0).sum()),flush=True)
    out.flush();del out;tmp.replace(path)

def variants(b,a,base):
    part="test" if b.d.name=="test" else "train"
    if not (OUT/f"corrections_{part}.npy").is_file():build(part)
    x=np.load(OUT/f"corrections_{part}.npy",mmap_mode="r")[b.d.rows]
    return dict(zip(["serial","local_only","global_only","exact_only"],x.T))

def main():
    write(OUT/"choice.json",{**SPEC,"sha256":digest(ROOT/"v41/template.py")})
    assert signatures("диван прямой раскладной")==("",)*4
    assert signatures("сервер hp dl580 gen10 в Москве")[1]==signatures("сервер hp dl585 gen20 в Москве")[1]!=""
    build("train")
    ref=reference()
    old=pd.read_csv(ROOT/"results_v40/implicit/per_query.csv.gz",usecols=["query_index","implicit"],float_precision="round_trip").set_index("query_index")
    rows=[];coverage={}
    for d in range(5):
        b=Boundary(d,labels=True);a,base,v39=sample39(b);v40=v39+implicit(b,a,base)["implicit"]
        signals=variants(b,a,base); names=list(signals)
        f=frame(b,dict(v39=v39,v40=v40,**{k:v40+v for k,v in signals.items()}),ref)
        np.testing.assert_allclose(f.v40,old.loc[f.query_index,"implicit"],atol=2e-15,rtol=0)
        for k,val in signals.items():
            span=np.maximum.reduceat(val,b.starts)-np.minimum.reduceat(val,b.starts)
            f["active_"+k]=pd.Series(span>1e-8,index=b.d.group[b.starts]).loc[f.query_index].to_numpy()
        coverage[str(d)]={"eligible":len(f),"active_serial":int(f.active_serial.sum()),"metric_changed":int((np.abs(f.serial-f.v40)>1e-14).sum())}
        rows.append(f)
        del b,a,base
    full=pd.concat(rows,ignore_index=True)
    compare39(full,names,OUT)
    results={}
    for k in names:
        s=details(full.drop(columns="v15").rename(columns={"v40":"v15",k:"candidate"}))
        results[k]=json.loads(json.dumps(s).replace("v15","v40"))
    write(OUT/"against_v40.json",results);r=results["serial"]
    qualified=all(r["days"][d]["vs_v40"]["mean"]>0 for d in ("3","4")) and r["early"]["vs_v40"]["mean"]>0 and r["fold_wins"]>=3 and all(r[x]["weighted_vs_v40"]["mean"]>0 for x in ("all","late"))
    write(OUT/"decision.json",dict(qualified=qualified,coverage=coverage))
    print("V40",r["all"]["vs_v40"],r["late"]["vs_v40"],r["late"]["weighted_vs_v40"],flush=True)

if __name__=="__main__":main()
