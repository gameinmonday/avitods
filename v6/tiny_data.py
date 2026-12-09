"""Corpus-independent Russian text hashing and complete-query feature preparation."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import zlib

import numpy as np
import pandas as pd

Q_LEN, T_LEN = 6, 11
WORD_BUCKETS, CHAR_BUCKETS = 4096, 2048
TOKEN = re.compile(r"[а-яёa-z]+|\d+(?:[.,]\d+)?", re.I)
RAW = ("pctr", "price", "item_age_days", "user_known", "user_history_present", "user_views_7d",
       "user_item_views_7d", "user_logcat_views_7d", "user_item_hours_since_view",
       "user_logcat_view_share_7d", "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
       "price_vs_user_logcat_median_7d")
ARRAYS = ("x", "q", "t", "cat", "group", "day", "y")
VERSION = "tiny-raw-v1"


@dataclass
class Prepared:
    x: np.ndarray
    q: np.ndarray
    t: np.ndarray
    cat: np.ndarray
    group: np.ndarray
    day: np.ndarray
    y: np.ndarray
    names: list


def bucket(value, n):
    return 1 + zlib.crc32(value.encode("utf-8")) % n


@lru_cache(maxsize=180000)
def token_ids(word):
    # A shared stem bucket retains Russian inflection matches. Boundary trigrams
    # keep separate information about spelling, short model codes and endings.
    stem = word[:5] if len(word) > 5 and not word[0].isdigit() else word
    return (bucket(stem, WORD_BUCKETS), bucket("^" + word[:3], CHAR_BUCKETS), bucket(word[-3:] + "$", CHAR_BUCKETS))


@lru_cache(maxsize=38000)
def tokenize(text, width):
    return tuple(token_ids(w) for w in TOKEN.findall(text.lower().replace("ё","е"))[:width])


def encode_column(series, width):
    index, unique = pd.factorize(series.fillna("").astype(str), sort=False)
    table = np.zeros((len(unique),width,3), dtype=np.uint16)
    for i, text in enumerate(unique):
        words = tokenize(text, width)
        if words:
            table[i,:len(words)] = words
    return table[index]


def lexical_values(q, t):
    qa, ta = q[:,:,0], t[:,:,0]
    qmask, tmask = qa>0, ta>0
    ql, tl = qmask.sum(1), tmask.sum(1)
    match = (qa[:,:,None] == ta[:,None,:]) & qmask[:,:,None] & tmask[:,None,:]
    have = match.any(2)
    positions = np.where(match, np.arange(T_LEN)[None,None,:], T_LEN).min(2)
    adjacent = have[:,1:] & have[:,:-1] & (positions[:,1:] > positions[:,:-1])
    char = ((q[:,:,1,None] == t[:,None,:,1]) | (q[:,:,2,None] == t[:,None,:,2])) & qmask[:,:,None] & tmask[:,None,:]
    return {"q_len":ql, "t_len":tl, "q_cover":have.sum(1)/ql.clip(min=1),
            "t_precision":match.any(1).sum(1)/tl.clip(min=1),
            "order_cover":(adjacent.sum(1)+have[:,0]) / ql.clip(min=1),
            "all_cover":(have.sum(1)==ql)&(ql>0), "q_first_pos":positions[:,0],
            "trigram":char.any(2).sum(1)/ql.clip(min=1)}


def numeric(frame, name):
    if name not in frame:
        return np.full(len(frame), np.nan, dtype=np.float32)
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float32, na_value=np.nan)


def collect(frames):
    if __package__:
        from .tiny_features import numeric_features
    else:
        from tiny_features import numeric_features
    chunks = {}
    known_groups = {}
    def append(key, values):
        chunks.setdefault(key, []).append(values)
    for frame in frames:
        if "search_id" not in frame:
            raise ValueError("search_id is required")
        identifiers=frame["search_id"]
        if identifiers.isna().any() or identifiers.eq("").any():
            raise ValueError("search_id contains a missing value")
        local, unique = pd.factorize(identifiers.astype(str), sort=False)
        global_ids=np.array([known_groups.setdefault(s,len(known_groups)) for s in unique],dtype=np.int32)
        append("group", global_ids[local])
        for name in RAW:
            append(name, numeric(frame,name))
        for name in ("category","location_id"):
            append(name, np.nan_to_num(numeric(frame,name),nan=-1).astype(np.int32))
        append("day",np.nan_to_num(numeric(frame,"day"),nan=-1).astype(np.int16))
        labels=numeric(frame,"target")
        if "target" in frame:
            nonempty=frame["target"].notna().to_numpy() & frame["target"].ne("").to_numpy()
            if np.any(nonempty & ~np.isin(labels,(0.,1.,3.))):
                raise ValueError("Nonmissing target values must be exactly 0, 1 or 3")
        append("y",np.nan_to_num(labels,nan=-1).astype(np.int8))
        empty = pd.Series("",index=frame.index,dtype=object)
        q=encode_column(frame.get("query",empty),Q_LEN)
        t=encode_column(frame.get("title",empty),T_LEN)
        append("q",q)
        append("t",t)
        for key,val in lexical_values(q,t).items(): append("lex_"+key,val.astype(np.float32))
    if not chunks or not sum(len(v) for v in chunks["y"]):
        raise ValueError("No rows supplied")
    def joined(key):
        pieces=chunks.pop(key)
        return pieces[0] if len(pieces)==1 else np.concatenate(pieces)
    group=joined("group")
    raw={name:joined(name) for name in RAW}
    lexical={key[4:]:joined(key) for key in list(chunks) if key.startswith("lex_")}
    category, location=joined("category"),joined("location_id")
    x,names=numeric_features(raw,group,lexical,category,location)
    del raw,lexical
    cat=np.column_stack([np.where(category<0,0,1+category%64),
                         np.where(location<0,0,1+location%512)]).astype(np.int16)
    return Prepared(x,joined("q"),joined("t"),cat,group,joined("day"),joined("y"),list(names))


def prepare_frame(frame):
    """Prepare a DataFrame containing one or more complete search result lists."""
    return collect([frame])


def read_data(path):
    use=set(RAW)|{"query","title","category","location_id","search_id","day","target"}
    for frame in pd.read_csv(path, usecols=lambda c:c in use, chunksize=50000, low_memory=False,
                             dtype={"search_id":"string","query":"string","title":"string"}, keep_default_na=False):
        yield frame


def cache_signature(path):
    path=Path(path).resolve()
    # Local cache only. Schema source changes and the raw file's filesystem state invalidate it.
    st=path.stat()
    digest=hashlib.sha256()
    digest.update(f"{VERSION}|{path}|{st.st_size}|{st.st_mtime_ns}".encode())
    for module in ("tiny_data.py","tiny_features.py"):
        digest.update((Path(__file__).parent/module).read_bytes())
    return digest.hexdigest()[:20]


def csv_data(path, cache_dir=None):
    if cache_dir is None:
        return collect(read_data(path))
    cache=Path(cache_dir)
    cache.mkdir(parents=True,exist_ok=True)
    signature=cache_signature(path)
    directory=cache/signature
    if not (directory/"names.json").exists():
        tmp=Path(tempfile.mkdtemp(dir=cache,prefix="building-"))
        try:
            data=collect(read_data(path))
            for name in ARRAYS: np.save(tmp/(name+".npy"),getattr(data,name))
            (tmp/"names.json").write_text(json.dumps(data.names))
            del data
            try:
                tmp.rename(directory)
            except OSError:
                if not (directory/"names.json").exists(): raise
        finally:
            if tmp.exists(): shutil.rmtree(tmp)
    return Prepared(*(np.load(directory/(name+".npy"),mmap_mode="r") for name in ARRAYS),
                    json.loads((directory/"names.json").read_text()))
