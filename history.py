"""Chronological aggregates. Labels mature for a full day before entering the history."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
VALID_DAY = 3
COLUMNS = ["day", "search_id", "item_id", "query", "title", "category", "location_id", "pctr", "target"]

def read(split):
    columns = COLUMNS if split == "train" else COLUMNS[:-1]
    result = []
    for frame in pd.read_csv(ROOT / "data" / f"{split}.csv.gz", usecols=columns, chunksize=120000):
        for name in ("item_id","search_id","query","title"):
            values = frame[name].fillna("")
            if name in ("query", "title"):
                values = values.str.lower().str.strip()
            frame[name] = pd.util.hash_pandas_object(values,index=False).to_numpy()
        if split == "test":
            frame["target"] = 0
        frame["category"] = frame["category"].fillna(-1).astype("int16")
        frame["location_id"] = frame["location_id"].fillna(-1).astype("int32")
        frame["day"] = frame["day"].astype("int16")
        frame["pctr"] = frame["pctr"].fillna(0).astype("float32")
        frame["target"] = frame["target"].astype("int8")
        result.append(frame)
    return pd.concat(result,ignore_index=True)

def dense(keys):
    return pd.factorize(keys, sort=False)[0].astype("int32")

def pair(first, second):
    return dense(first.astype("int64") * (int(second.max())+1) + second)

def normalised_gains(group, target):
    starts = np.r_[0,np.flatnonzero(group[:-1]!=group[1:])+1]
    sizes = np.diff(np.r_[starts,len(group)])
    n_contact = np.minimum(10,np.add.reduceat((target == 3).astype("int32"),starts))
    n_pos = np.minimum(10,np.add.reduceat((target > 0).astype("int32"),starts))
    discounts = np.r_[0,np.cumsum(1/np.log2(2+np.arange(10)))]
    idcg = 2*discounts[n_contact] + discounts[n_pos]
    return (target/np.repeat(np.maximum(idcg,1),sizes)).astype("float32")

def run():
    output = ROOT/"cache"
    output.mkdir(exist_ok=True)
    train, test = read("train"), read("test")
    ntrain, ntest = len(train),len(test)
    combined = pd.concat([train,test],ignore_index=True)
    del train,test
    day = combined.pop("day").to_numpy()
    pctr = combined.pop("pctr").to_numpy()
    y = normalised_gains(combined.pop("search_id").to_numpy(),combined.pop("target").to_numpy())
    print(ntrain,ntest, "mean normalized target",y[:ntrain].mean(), flush=True)
    keys = {k:dense(combined[k].to_numpy()) for k in ("category","location_id","query","title","item_id")}
    del combined
    valid = np.flatnonzero(day[:ntrain]>=VALID_DAY)
    source = {int(d):np.flatnonzero(day[:ntrain]==d) for d in np.unique(day[:ntrain])}
    days = sorted(source)
    restrict_future = {
        "train": [(d,source[d],source[d]) for d in days],
        "valid": [(VALID_DAY,valid,np.arange(len(valid)))],
        "test": [(int(day[ntrain:].min()),np.arange(ntrain,ntrain+ntest),np.arange(ntest))],
    }
    # The per-impression exposure means capture item quality across other searches.
    # History count and target posterior use separate clocks due to target horizon.
    specs = [("item", "item_id", None, True, 6), ("title", "title", None, True, 12),
             ("query_item", "query", "item_id", False, 4), ("query_title", "query", "title", False, 8),
             ("query_location", "query", "location_id", False, 35),
             ("category_location", "category", "location_id", False, 120), ("query", "query", None, False, 80)]
    columns=[]
    for prefix,_,_,get_pctr,_ in specs:
        columns += [prefix+"_past_log_impressions",prefix+"_past_gain"]
        if get_pctr:
            columns += [prefix+"_past_pctr"]
    outputs = {k:np.lib.format.open_memmap(output/f"history_{k}.part.npy",mode="w+",shape=(n,len(columns)),dtype="float32")
               for k,n in [("train",ntrain),("valid",len(valid)),("test",ntest)]}
    schedules = {}
    for split,descs in restrict_future.items():
        for d,idx,dest in descs:
            schedules.setdefault(d,[]).append((split,idx,dest))
    for prefix,first,second,get_pctr,smooth in specs:
        codes = keys[first] if second is None else pair(keys[first],keys[second])
        n = int(codes.max())+1
        counts = np.zeros(n,dtype="int32")
        matured = np.zeros(n,dtype="int32")
        total = np.zeros(n,dtype="float32")
        pctr_sum = np.zeros(n,dtype="float32") if get_pctr else None
        exposure_added=set()
        label_added=set()
        for cutoff, requests in sorted(schedules.items()):
            for d, idx in source.items():
                if d < cutoff and d not in exposure_added:
                    np.add.at(counts,codes[idx],1)
                    if get_pctr:
                        np.add.at(pctr_sum,codes[idx],pctr[idx])
                    exposure_added.add(d)
                if d+1 < cutoff and d not in label_added:
                    np.add.at(matured,codes[idx],1)
                    np.add.at(total,codes[idx],y[idx])
                    label_added.add(d)
            for split,idx,dest in requests:
                observed=counts[codes[idx]]
                mature=matured[codes[idx]]
                col=columns.index(prefix+"_past_log_impressions")
                outputs[split][dest,col]=np.log1p(observed)
                # Null conveys no published target. The weak fixed prior is scale-only.
                gain=(total[codes[idx]] + smooth*0.01)/(mature+smooth)
                gain[mature==0]=np.nan
                outputs[split][dest,col+1]=gain
                if get_pctr:
                    outputs[split][dest,col+2]=np.divide(pctr_sum[codes[idx]],np.maximum(1,observed),out=np.full(len(idx),np.nan,dtype="float32"),where=observed>0)
                if split!="train":
                    print(prefix,split, "exposure coverage",round((observed>0).mean(),4),"label coverage",round((mature>0).mean(),4),flush=True)
    (output/"history_names.json").write_text(json.dumps(columns))
    for k,out in outputs.items():
        out.flush()
        (output/f"history_{k}.part.npy").rename(output/f"history_{k}.npy")
    print("history complete",columns,flush=True)
if __name__ == "__main__":
    run()
