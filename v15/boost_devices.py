"""Fixed typed electronics-model extraction for the V15 pairwise ranker."""
from functools import lru_cache
import re
import unicodedata

import numpy as np
import pandas as pd

FAMILIES = {
    "iphone": "iphone айфон", "ipad": "ipad айпад", "galaxy": "galaxy галакси самсунг samsung",
    "redmi": "redmi редми", "poco": "poco поко", "pixel": "pixel пиксель",
    "honor": "honor хонор", "huawei": "huawei хуавей", "oneplus": "oneplus ванплас",
    "rtx": "rtx ртх", "gtx": "gtx гтх", "rx": "rx рх", "ryzen": "ryzen райзен",
    "playstation": "playstation ps плейстейшн пс", "airpods": "airpods аирподс",
    "thinkpad": "thinkpad синкпад", "macbook": "macbook макбук", "gopro": "gopro гопро",
}
BRANDS = {word: family for family, words in FAMILIES.items() for word in words.split()}
ALIASES = {"про":"pro", "макс":"max", "ультра":"ultra", "мини":"mini", "плюс":"plus",
           "нот":"note", "эйр":"air", "лайт":"lite", "ти":"ti", "супер":"super"}
PREFIX = set("a s z m x p t v y c note mate nova fold flip gt neo".split())
QUALIFIERS = set("pro max ultra mini plus air lite ti super xt fe se slim digital oled".split())
UNITS = set("gb гб tb тб гбайт дюйма дюймов inch inches mah мач watt вт".split())
CAPACITY = {"32", "64", "128", "256", "512", "1024", "2048"}
WORDS = re.compile(r"[a-zа-я]+|[0-9]+")
FIELDS = ("family", "exact_core", "exact_configuration", "conflict", "early_exact")


def tokens(s):
    s = unicodedata.normalize("NFKC", s).casefold().replace("ё", "е")
    return [ALIASES.get(word, word) for word in WORDS.findall(s)]


def models(words):
    result = []
    for i, word in enumerate(words):
        family = BRANDS.get(word)
        if family is None:
            continue
        for j in range(i + 1, min(i + 7, len(words))):
            if words[j] in BRANDS and BRANDS[words[j]] != family:
                break
            number = words[j]
            if not number.isdigit():
                continue
            if len(number) > 4 or number in CAPACITY or (j+1 < len(words) and words[j+1] in UNITS):
                break
            prefix = words[j-1] if j > i+1 and words[j-1] in PREFIX else ""
            if family == "ryzen" and len(number) == 1 and j+1 < len(words) and re.fullmatch(r"[0-9]{4}", words[j+1]):
                j += 1
                number = words[j]
            qualifier = tuple(sorted(set(w for w in words[j+1:j+4] if w in QUALIFIERS)))
            result.append((family, prefix+number, qualifier, i))
            break
    return result


@lru_cache(maxsize=60000)
def query_model(query):
    candidates = models(tokens(query))
    return candidates[0][:3] if candidates else None


def title_flags(key, title):
    title_words = tokens(title)
    same_family = any(BRANDS.get(w) == key[0] for w in title_words)
    parsed = [m for m in models(title_words) if m[0] == key[0]]
    matching = [m for m in parsed if m[1] == key[1]]
    complete = [m for m in matching if m[2] == key[2]]
    return (same_family, bool(matching), bool(complete), bool(parsed) and not bool(complete),
            any(m[3] <= 1 for m in complete))


def build(root, out, split):
    groups = np.load(root / "cache" / f"g_{split}.npy", mmap_mode="r")
    matrix = np.lib.format.open_memmap(out/f"typed_{split}.partial.npy", mode="w+",
                                      dtype="uint8", shape=(len(groups), len(FIELDS)))
    offset = 0
    for frame in pd.read_csv(root/"data"/f"{split}.csv.gz", usecols=["query","title"], dtype=str,
                             keep_default_na=False, chunksize=120000):
        codes, queries = pd.factorize(frame["query"], sort=False)
        keys = [query_model(q) for q in queries]
        relevant = np.array([key is not None for key in keys])[codes]
        ix = np.flatnonzero(relevant)
        titles = frame["title"].to_numpy()
        if len(ix):
            matrix[offset+ix] = [title_flags(keys[codes[j]], titles[j]) for j in ix]
        offset += len(frame)
    if offset != len(groups):
        raise ValueError("CSV and canonical group counts differ")
    matrix.flush()
    del matrix
    (out/f"typed_{split}.partial.npy").replace(out/f"typed_{split}.npy")
