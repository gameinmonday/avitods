"""Build tabular per-candidate features within each search, in original row order."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
DATA = ROOT / "data"

def save_array(name, arr):
    tmp = CACHE / (name + ".part.npy")
    np.save(tmp, arr)
    tmp.replace(CACHE / (name + ".npy"))

def prepare(split):
    path = DATA / f"{split}.csv.gz"
    cols = list(pd.read_csv(path, nrows=0))
    raw = [x for x in cols if x not in ("search_id","item_id","day","target","query","title")]
    schema = {x:"float32" for x in raw}
    schema.update(day="int16",search_id="string", item_id="string")
    if split == "train":
        schema["target"]="uint8"
    df = pd.read_csv(path, usecols=list(schema),dtype=schema, keep_default_na=True)
    ids = df.pop("search_id")
    assert ids.is_monotonic_increasing and ids.notna().all()
    g = (ids.ne(ids.shift(fill_value="")).to_numpy(dtype=np.int32).cumsum(dtype=np.int32)-1)
    del ids
    item = df.pop("item_id")
    assert item.notna().all()
    within = pd.Series(np.arange(len(df),dtype=np.int32)).groupby(g,sort=False).cumcount().to_numpy(dtype=np.int32)
    assert ((item >= item.shift(fill_value="")).to_numpy() | (within==0)).all()
    assert ((item != item.shift(fill_value="")).to_numpy() | (within==0)).all()
    del item
    day = df.pop("day").to_numpy()
    print(split,len(day),np.unique(day,return_counts=True),np.unique(g[1:][day[1:]!=day[:-1]]).size,flush=True)
    assert (df.index.to_series().groupby(g,sort=False).size() > 0).all()
    save_array(f"day_{split}",day)
    save_array(f"g_{split}",g)
    save_array(f"item_{split}",within)
    if split=="train":
        valid=(day>=3)
        save_array("valid_mask",valid)
        y=df.pop("target").to_numpy()
        save_array("y_train",y)
        ids_pos=np.bincount(g,weights=(y>0))>0
        starts=np.r_[0,np.flatnonzero(g[1:]!=g[:-1])+1]
        print("searches/day",np.unique(day[starts],return_counts=True),"positive/day",np.unique(day[starts][ids_pos],return_counts=True),np.unique(y,return_counts=True),flush=True)
    feats={k:df[k].to_numpy() for k in raw}
    groups=df.groupby(g,sort=False)
    sizes=np.bincount(g).astype("float32")
    qsize=sizes[g]
    feats["query_size"]=qsize
    for name in ["pctr","price","item_age_days","user_logcat_view_share_7d","price_vs_user_logcat_median_7d"]:
        s=df[name]
        grouped=s.groupby(g,sort=False)
        rank=grouped.rank(method="average",pct=True).to_numpy(dtype="float32")
        feats[name+"_pct"]=rank
        if name in ["user_logcat_view_share_7d","price_vs_user_logcat_median_7d"]:
            continue
        a=s.to_numpy()
        if name!="pctr":
            a=np.log1p(np.maximum(a,0))
        grouped=pd.Series(a).groupby(g,sort=False)
        median=grouped.median().to_numpy()[g]
        av=grouped.mean().to_numpy()[g]
        std=grouped.std(ddof=0).to_numpy()[g]
        feats[name+"_z"]=(a-av)/(std+1e-7)
        feats[name+"_minus_median"]=a-median
        feats[name+"_group_median"]=median
        feats[name+"_group_std"]=std
        if name=="pctr":
            hi=grouped.max().to_numpy()[g]
            feats["pctr_below_best"]=hi-a
            feats["pctr_fraction_best"]=a/(hi+1e-7)
    for k in ["location_id","category","price"]:
        joint=df.groupby([g,k],sort=False,dropna=False)[k].transform("size").to_numpy(dtype="float32")
        if k=="category" and (joint==qsize).all():
            continue
        feats[k+"_share"]=joint/qsize
        maxcount=pd.Series(joint).groupby(g,sort=False).max().to_numpy()[g]
        feats[k+"_is_modal"]=(joint==maxcount)
        if k=="location_id":
            feats[k+"_max_share"]=maxcount/qsize
            feats[k+"_nunique"]=groups[k].nunique().to_numpy()[g]
            grp=df.groupby([g,k],sort=False,dropna=False)["pctr"]
            feats["location_pctr_frac"]=df.pctr/(grp.transform("max")+1e-7)
            feats["location_pctr_pct"]=grp.rank(method="average",pct=True)
    bestprice=df.price.where(df.pctr.eq(groups.pctr.transform("max"))).groupby(g,sort=False).median().to_numpy()[g]
    feats["relative_price_to_top_pctr"]=np.log1p(df.price.clip(lower=0))-np.log1p(np.maximum(bestprice,0))
    feats["abs_price_vs_user_logcat_median"]=df.price_vs_user_logcat_median_7d.abs()
    feats["seen_item"]=(df.user_item_views_7d>0)
    feats["seen_item_share"]=(df.user_item_views_7d / np.maximum(df.user_views_7d,1))
    feats["more_recent_item_logcat"]=df.user_logcat_hours_since_view-df.user_item_hours_since_view
    for k in ["user_item_views_7d","user_logcat_views_7d"]:
        vals=df[k].fillna(0)
        feats[k+"_any_fraction"]=(vals>0).groupby(g,sort=False).mean().to_numpy(dtype="float32")[g]
    names=list(feats)
    if split=="train":
        (CACHE/"names.json").write_text(json.dumps(names))
    else:
        assert json.loads((CACHE/"names.json").read_text())==names
    tmp=CACHE/f"X_{split}.part.npy"
    X=np.lib.format.open_memmap(tmp,mode="w+",shape=(len(df),len(names)),dtype=np.float32)
    for j,k in enumerate(names):
        X[:,j]=feats[k]
    X.flush()
    del X
    tmp.replace(CACHE/f"X_{split}.npy")
    print(split, "finished",len(names),flush=True)

if __name__=="__main__":
    CACHE.mkdir(exist_ok=True)
    for split in ("train","test"):
        prepare(split)
