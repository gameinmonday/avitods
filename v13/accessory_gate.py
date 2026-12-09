"""One fixed narrow penalty for accessory-first titles under handset-model search intent."""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import unicodedata

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate import PreparedNDCG, paired_delta
from v12.text_margin import predict as text_margin
from v9.pctr_gate import make_predictors, references

OUT = ROOT / "results_v13/accessory_gate"
DEVICES = ["iphone", "айфон", "ipad", "айпад", "galaxy", "галакси", "галакси", "redmi", "редми",
           "poco", "поко", "pixel", "пиксель", "xiaomi", "сяоми", "samsung", "самсунг", "honor",
           "хонор", "huawei", "хуавей", "oneplus", "ванплас"]
ACCESSORY = (r"(?:чехол|чехлы|чехла|чехлов|кейс|кейсы|бампер|бамперы|накладка|накладки|"
             r"стекло|стекла|бронестекло|пленка|пленки|(?:защитн(?:ое|ая|ые)|закаленн(?:ое|ые)) (?:стекло|стекла|пленка|пленки)|"
             r"зарядка|зарядки|зарядное устройство|зарядный кабель|кабель|кабели|"
             r"дисплей|экран|аккумулятор|батарея|case|cover|charger|screen protector)")
INTENT = (r"(?:чех\w*|кейс\w*|бампер\w*|накладк\w*|стекл\w*|бронестекл\w*|пленк\w*|заряд\w*|"
          r"кабел\w*|диспле\w*|экран\w*|аккумулятор\w*|батаре\w*|запчаст\w*|ремонт\w*|"
          r"разбор\w*|case|cases|cover|covers|charger|cable|battery|screen|glass|protector)")
BRAND = re.compile(r"\b(?:" + "|".join(sorted(set(DEVICES), key=lambda x: (-len(x), x))) + r")(?=\b|\d)")
DEVICE_MODEL = r"(?<![а-яa-z0-9])(?:[a-zа-я]{0,2}\d{1,3}[a-zа-я]{0,2})(?![а-яa-z0-9])"
MODEL = re.compile(DEVICE_MODEL)
CAPACITY = {"16", "32", "64", "128", "256", "512"}
CAPACITY_UNIT = {"гб", "gb", "гбайт", "тб", "tb", "дюйм", "дюйма", "дюймов", "inch", "inches"}
START = re.compile(r"^" + ACCESSORY + r"\b")
EXPLICIT = re.compile(r"\b" + INTENT + r"\b")
PENALTY = .12


def normalized(s):
    return re.sub(r"[^a-zа-я0-9]+", " ", unicodedata.normalize("NFKC", s).casefold().replace("ё", "е")).strip()


@lru_cache(maxsize=60000)
def device_query(s):
    q = normalized(s)
    brand = BRAND.search(q)
    if not brand or EXPLICIT.search(q):
        return False
    tail = q[brand.end():].strip()
    words = tail.split()
    for i, w in enumerate(words):
        if not MODEL.fullmatch(w) or w.endswith(("gb", "гб", "tb", "тб")):
            continue
        if i+1 < len(words) and words[i+1] in CAPACITY_UNIT:
            continue
        if w in CAPACITY and (i != 0 or w != "16"):
            continue
        return True
    return False


def freeze():
    OUT.mkdir(exist_ok=True, parents=True)
    spec = dict(anchor="Exact V12 text_margin", penalty=PENALTY, devices=sorted(set(DEVICES)),
                accessory_prefix_regex=START.pattern, exclude_accessory_intent_regex=EXPLICIT.pattern,
                model_token_regex=DEVICE_MODEL, capacities=sorted(CAPACITY), units=sorted(CAPACITY_UNIT),
                model_rule="After first device token, require one model code. Exclude capacity followed by a unit and plain capacity numbers except 16 immediately after the device.",
                normalization="NFKC, casefold, ё→е, replace non Russian/Latin/digits with spaces",
                fallback="Original V12 for any untriggered listing. Accessory words later in title never trigger.",
                variants=1)
    path=OUT/"recipe.json"
    if path.exists() and json.loads(path.read_text()) != spec:
        raise ValueError("Frozen experiment configuration already exists and differs")
    path.write_text(json.dumps(spec, indent=2, ensure_ascii=False))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flags(part):
    batches = []
    for frame in pd.read_csv(ROOT/f"data/{part}.csv.gz", usecols=["query", "title"], dtype=str,
                             keep_default_na=False, chunksize=120000):
        codes, queries = pd.factorize(frame["query"], sort=False)
        active = np.array([device_query(q) for q in queries])[codes]
        mask = np.zeros(len(frame), dtype=bool)
        idx = np.flatnonzero(active)
        mask[idx] = [bool(START.search(normalized(s))) for s in frame.title.to_numpy()[idx]]
        batches.append(mask)
    mask=np.concatenate(batches)
    assert len(mask) == len(np.load(ROOT/f"cache/g_{part}.npy",mmap_mode="r"))
    np.save(OUT/f"mask_{part}.npy",mask)
    return mask


def scores(day, mask, phrase):
    g,item,y,v3,tiny,pctr,_ = references(day)
    anchor = make_predictors(g,v3,tiny,pctr)[0]
    v12 = text_margin(g,item,anchor,phrase)
    return g,item,y,anchor,v12,v12-PENALTY*mask


def summarize(frame):
    return dict(n=len(frame), **{k:float(frame[k].mean()) for k in ("blend99", "v12", "candidate")},
                vs_v12=paired_delta(frame.candidate,frame.v12), vs_blend99=paired_delta(frame.candidate,frame.blend99),
                wins=int((frame.candidate>frame.v12).sum()),losses=int((frame.candidate<frame.v12).sum()),
                eligible_queries_with_flagged_candidate=int(frame.flagged.sum()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["freeze","evaluate","test"])
    a=parser.parse_args()
    digest=freeze()
    if a.stage=="freeze":
        print(digest, flush=True)
        return
    assert device_query("iPhone 14 Pro") and device_query("Самсунг Galaxy S23") and device_query("iphone14")
    assert not device_query("чехол айфон 14") and not device_query("самсунг 128 гб") and not device_query("айфон")
    assert START.search(normalized("Защитное стекло iPhone 15")) and not START.search(normalized("iPhone 15 + чехол"))
    part="test" if a.stage=="test" else "train"
    mask=flags(part)
    phrase=np.load(ROOT/f"results_v9/text/phrase_{part}.npy",mmap_mode="r")
    if part=="test":
        *_,score=scores("test",mask,phrase)
        np.save(OUT/"pred_test.npy",score)
        return
    days=np.load(ROOT/"cache/day_train.npy",mmap_mode="r")
    historical=pd.read_csv(ROOT/"results_v12/text_margin/per_query.csv.gz",
                           usecols=["day","query_index","candidate","blend99"],float_precision="round_trip")
    frames=[]; detail={}
    for day in range(5):
        ix=days==day
        g,item,y,anchor,v12,candidate=scores(day,mask[ix],phrase[ix])
        m=PreparedNDCG(g,item,y); eligible=m.ideal>0
        frame=pd.DataFrame(dict(query_index=m.group_ids[eligible],day=day,
                                flagged=np.logical_or.reduceat(mask[ix],m.starts)[eligible],
                                blend99=m.per_query(anchor)[eligible],v12=m.per_query(v12)[eligible],
                                candidate=m.per_query(candidate)[eligible]))
        prev=historical[historical.day==day].set_index("query_index").loc[frame.query_index]
        np.testing.assert_allclose(frame.v12,prev.candidate,rtol=0,atol=1e-14)
        np.testing.assert_allclose(frame.blend99,prev.blend99,rtol=0,atol=1e-14)
        detail[str(day)]=dict(**summarize(frame),flagged_impressions=int(mask[ix].sum()))
        frames.append(frame)
    all_rows=pd.concat(frames,ignore_index=True)
    all_rows.to_csv(OUT/"per_query.csv.gz",index=False,float_format="%.17g")
    doc=dict(frozen_sha256=digest,flags=int(mask.sum()),days=detail,all=summarize(all_rows),forward=summarize(all_rows[all_rows.day>0]))
    (OUT/"report.json").write_text(json.dumps(doc,indent=2))
    print(doc["all"],flush=True)


if __name__=="__main__":
    main()
