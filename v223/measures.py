"""Parse one price denominator per row, retaining style and ambiguity indicators."""
from functools import lru_cache
from pathlib import Path
import argparse
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_v223/measures"

GB, MASS, VOLUME, LENGTH, POWER, CHARGE, INCH, COUNT, AREA, DISPLAY = range(1, 11)
SPACED, CYRILLIC, CAPITAL, DECIMAL, END, MULTIPLE = (1 << i for i in range(6))
UNITS = {}
for group, scale, tokens in (
    (GB, 1, "гб gb гигабайт гигабайта гигабайтов гигов"),
    (GB, 1024, "тб tb терабайт терабайта терабайтов"),
    (MASS, 1, "г гр грамм грамма граммов"),
    (MASS, 1000, "кг kg килограмм килограмма килограммов"),
    (VOLUME, 1, "мл ml миллилитров миллилитра миллилитр"),
    (VOLUME, 1000, "л l литр литра литров"),
    (LENGTH, 1, "мм mm миллиметр миллиметров миллиметра"),
    (LENGTH, 10, "см cm сантиметр сантиметра сантиметров"),
    (LENGTH, 1000, "м m метр метра метров"),
    (POWER, 1, "вт w ватт ватта"),
    (POWER, 1000, "квт kw киловатт киловатта"),
    (CHARGE, 1, "мач mah"),
    (CHARGE, 1000, "ач ah"),
    (INCH, 1, 'дюйм дюйма дюймов inch inches " ″'),
    (COUNT, 1, "шт штука штуки штук pcs"),
    (DISPLAY, 1, "гц hz герц"),
):
    for word in tokens.split():
        UNITS[word] = (group, scale)

NUM = r"[0-9]{1,6}(?:[.,][0-9]{1,3})?"
UN = "|".join(sorted(UNITS, key=lambda x: (-len(x), x)))
AMOUNT = re.compile(rf"(?<![\w.,])({NUM})(\s*)({UN})(?!\w)", re.I)
DIM = re.compile(
    rf"(?<![\w.,])({NUM})\s*[xх×*]\s*({NUM})(?:\s*[xх×*]\s*({NUM}))?"
    rf"(?!\d)(\s*)(мм|см|м|mm|cm|m)?(?!\w)", re.I)
RANGE = re.compile(r"[0-9]\s*(?:[-–—]|до)\s*$")
DIGIT = re.compile(r"[0-9]")
CYR = re.compile("[а-я]", re.I)
NONE = (0, 0., 0)


def number(t):
    return float(t.replace(",", "."))


def style(s, m, raw, gap, unit):
    return (SPACED * bool(gap) | CYRILLIC * bool(CYR.search(unit))
            | CAPITAL * unit.isupper() | DECIMAL * ("," in raw or "." in raw)
            | END * (not s[m.end():].strip(" .,!;)")))


@lru_cache(maxsize=60000)
def measure(s, category):
    if not DIGIT.search(s):
        return NONE
    # In category 10, 5x112 frequently describes wheels. Avoid area inference here.
    if category in (2, 19, 20, 31):
        dims = list(DIM.finditer(s))
        if dims:
            d = dims[0]
            if len(dims) > 1 or d[3] or RANGE.search(s[:d.start()]):
                return NONE
            side1, side2 = number(d[1]), number(d[2])
            # Infer only common formats with both sides in one plausible band.
            if d[5]:
                factor = UNITS[d[5].lower()][1]
            elif 10 <= min(side1, side2) <= max(side1, side2) <= 350:
                factor = 10
            elif 400 <= min(side1, side2) <= max(side1, side2) <= 6000:
                factor = 1
            else:
                return NONE
            if min(side1, side2) <= 0:
                return NONE
            return AREA, side1 * side2 * factor**2, style(s, d, d[1] + d[2], d[4], d[5] or "")

    parts = []
    for m in AMOUNT.finditer(s):
        raw, space, unit = m.groups()
        key = unit.lower()
        group, factor = UNITS[key]
        n = number(raw)
        if n <= 0 or RANGE.search(s[:m.start()]):
            continue
        if key == "г" and 1900 <= n <= 2100:
            continue
        if group == INCH and not 5 <= n <= 150:
            continue
        if group == COUNT and (n > 500 or int(n) != n):
            continue
        if group == LENGTH and key in ("м", "m") and n > 100:
            continue
        if group == GB and n * factor > 65536:
            continue
        parts.append((group, n * factor, style(s, m, raw, space, unit)))
    if not parts:
        return NONE
    # For 8 GB RAM + 256 GB storage take the larger quantity. Mark competing readings.
    if any(v[0] == GB for v in parts):
        relevant = [v for v in parts if v[0] == GB]
        k, q, flag = max(relevant, key=lambda v: v[1])
    else:
        relevant = parts
        k, q, flag = parts[0]
    if len({v[:2] for v in relevant}) > 1:
        flag |= MULTIPLE
    return k, q, flag


def check():
    assert measure("1 ТБ", 97)[:2] == measure("1024gb", 97)[:2] == (GB, 1024)
    assert measure("моющее средство 1,5 л", 5)[:2] == measure("1500ml", 5)[:2] == (VOLUME, 1500)
    assert measure("груз 0.5кг", 2)[:2] == measure("500 г", 2)[:2] == (MASS, 500)
    assert measure("Матрас 160x200 см", 20)[:2] == measure("Матрас 2000×1600", 20)[:2] == (AREA, 3200000)
    assert measure("Матрас 1.6х2 м", 20)[:2] == measure("Матрас 160*200", 20)[:2]
    assert measure("Коробка 10х10х20 см", 20) == NONE
    assert measure("5х112", 10) == NONE
    assert measure("Провод 25-35 см", 19) == NONE
    assert measure("альбом 2020 г", 5) == NONE
    assert measure("1 шт", 7)[:2] == (COUNT, 1)
    assert measure("стол б/у", 20) == NONE
    assert measure("Кофемолка 1.25кВт", 2)[:2] == (POWER, 1250)
    assert measure("Диагональ 27″", 101)[:2] == (INCH, 27)
    assert measure("Телефон 8GB + 256 ГБ", 97) == (GB, 256, MULTIPLE | SPACED | CYRILLIC | CAPITAL | END)
    assert measure("Телефон 8/256gb", 97) == (GB, 256, END)
    assert measure("Нить 50 см", 7)[:2] == measure("0,5м", 7)[:2] == (LENGTH, 500)
    assert measure("Шуруповёрт 2 ач", 19)[:2] == (CHARGE, 2000)


def prepare(days):
    """Use only the requested dates and never cache strings, IDs or human actions."""
    check()
    OUT.mkdir(exist_ok=True, parents=True)
    split = np.load(ROOT / "cache/day_train.npy", mmap_mode="r")
    dtype = np.dtype([("kind", "u1"), ("value", "<f4"), ("flags", "u1")])
    data = np.zeros((len(split), 2), dtype=dtype)
    at = 0
    cols = ["category", "query", "title", "day"]
    for batch in pd.read_csv(ROOT / "data/train.csv.gz", usecols=cols, keep_default_na=False, chunksize=50000):
        end = at + len(batch)
        np.testing.assert_array_equal(batch.day, split[at:end])
        ix = np.flatnonzero(np.isin(split[at:end], days))
        if len(ix):
            cat = batch.category.to_numpy()[ix]
            for j, col in enumerate(("query", "title")):
                args = zip(batch[col].to_numpy()[ix], cat)
                data[at + ix, j] = np.fromiter((measure(s, int(c)) for s, c in args), dtype=dtype, count=len(ix))
        at = end
    assert at == len(split)
    for day in days:
        rows = data[split == day]
        np.savez_compressed(OUT / f"day{day}.npz", parts=rows)
        print(day, len(rows), np.bincount(rows["kind"][:, 1]), flush=True)
    measure.cache_clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("period", choices=("early", "late", "test-parser"))
    phase = p.parse_args().period
    if phase == "test-parser":
        check()
    else:
        prepare([0, 1, 2] if phase == "early" else [3, 4])
