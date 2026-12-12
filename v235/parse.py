"""Price denominators for electronics. Only title, query and current category are read."""
from functools import lru_cache
import re
import numpy as np
from v223.measures import measure, GB, MULTIPLE

CATEGORIES = (6, 31, 84, 96, 97, 98, 101)
(UNKNOWN, IPHONE, SAMSUNG, XIAOMI, PHONE, TABLET, SONY, XBOX, NINTENDO, STEAM,
 OTHER_CONSOLE, GRAPHICS, MEMORY, DRIVE, DESKTOP, NOTEBOOK) = range(16)
PHONE_FAMILIES = (IPHONE, SAMSUNG, XIAOMI, PHONE)
CONSOLES = (SONY, XBOX, NINTENDO, STEAM, OTHER_CONSOLE)
SYSTEMS = (DESKTOP, NOTEBOOK)
STORAGE, RAM, VRAM = 1, 2, 3
EXPLICIT, BARE, KIT, PAIR, AMBIGUOUS, EXTRA, FAULT, POSTFIX, TEMPLATE = [1 << i for i in range(9)]
TYPES = np.dtype([
    ("family","u1"), ("role","u1"), ("sku","u4"), ("gb","f4"), ("ram","f4"),
    ("flags","u2"), ("prior","f4"), ("known","u1"),
])

APPLE = re.compile(r"iphone|айфон|ифон|i ?ph[oо]n[eе]|а[ий] ?ф[оo]н")
DEVICE = [
    (TABLET, re.compile(r"планшет|айпад|ipad|tablet|galaxy ?tab")),
    (NOTEBOOK, re.compile(r"ноут|макбук|macbook|thinkpad|laptop|ideapad|vivobook")),
    (DESKTOP, re.compile(r"системный блок|игровой пк|компьютер|моноблок|imac|mac mini")),
    (SONY, re.compile(r"play ?station|плейсте|плейстэ|(?:^|\W)(?:ps|пс)\s?[1-5]\b|дуалшок|dualshock|dualsense")),
    (XBOX, re.compile(r"xbox|x box|иксбокс|икс бокс")),
    (NINTENDO, re.compile(r"nintendo|нинтендо|switch|свитч")),
    (STEAM, re.compile(r"steam ?deck|стим ?дек")),
    (IPHONE, APPLE),
    (GRAPHICS, re.compile(r"видеокарт|\b(?:rtx|gtx|rx|рх|ртх|гтх) ?\d|geforce|radeon|nvidia|gddr")),
    (MEMORY, re.compile(r"оператив|озу|\bram\b|(?:ddr|ддр) ?[2-5]?")),
    (DRIVE, re.compile(r"ssd|hdd|жестки[йе] диск|ссд|накопител|флешк|флэшк|micro ?sd|nvme|sdxc|карт[аы] памяти")),
    (SAMSUNG, re.compile(r"samsung|самсунг|галакси|galaxy")),
    (XIAOMI, re.compile(r"xiaomi|сяоми|ксяоми|redmi|редми|poco|поко")),
    (PHONE, re.compile(r"телефон|смартфон|google pixel|пиксель|honor|realme|huawei|oneplus|nokia")),
]
AMT = re.compile(r"(?<![0-9])([0-9]{1,5}(?:[.,][0-9]{1,2})?)\s*([тtгg][бb]|гигабайт[а-я]*|терабайт[а-я]*|гигов)(?![a-zа-я])")
TWO = re.compile(r"(?<!\d)([0-9]{1,2})\s*(?:[гg][бb])?\s*[/+|]\s*([0-9]{2,4})\s*(?:[гg][бb])?(?![0-9])")
STICKS = re.compile(r"(?<![0-9])([248])\s*[xх*×]\s*([0-9]{1,2})\s*(?:[гg][бb])?(?![0-9])")
NUMBER = re.compile(r"(?<![a-zа-я0-9])([0-9]{2,4})(?![a-zа-я0-9])")
ALLOW_BARE = {64, 128, 256, 512, 1024, 2048}
ALLOW_RAM = {1, 2, 3, 4, 6, 8, 12, 16, 18, 24, 32, 48, 64, 96, 128, 192, 256}
MORE = re.compile(r"комплект|набор|\+\s*(?:игр|диск|чехол|джой|геймпад|подпис)|в подарок|вместе с|\bбандл")
BROKEN = re.compile(r"разбор|неисправ|нерабоч|не рабоч|не включ|на запчаст|под ремонт|донор|дефект|разбит|поврежден")
RAM_HINT = re.compile(r"озу|ram|оператив|ddr|ддр")
STORAGE_HINT = re.compile(r"ssd|hdd|ссд|жестк|пзу|rom|nvme|накопител")
LABEL = re.compile(r",\s*[0-9]{1,4}\s+(?:ГБ|GB|ТБ|TB)\b")


def normalized(t):
    return t.casefold().replace("ё", "е").replace("−", "-")


def family(s, cat):
    if cat == 31:
        return DESKTOP
    if cat == 98:
        return NOTEBOOK
    if cat == 96:
        return TABLET
    for i, rx in DEVICE:
        if rx.search(s):
            return i
    return {84: PHONE, 97: OTHER_CONSOLE}.get(cat, UNKNOWN)


def model(s, f):
    """Integer codes are compared only inside the same family. Absence means unknown."""
    if f == IPHONE:
        m = re.search(r"(?:iphone|айфон|ифон|ай фон)\s*([5-9]|1\d|xr|xs|x|se)(?!\d)", s)
        if not m:
            return 0
        series = int(m[1]) if m[1].isdigit() else dict(x=30, xr=31, xs=32, se=33)[m[1]]
        suffix = re.match(r"[\s-]*(pro ?max|про ?макс|pro|про|plus|плюс|mini|мини|max|макс)", s[m.end():])
        return series * 10 + (1 + ["pro max", "pro", "plus", "mini", "max"].index(
            suffix[1].replace("про","pro").replace("макс","max").replace("плюс","plus")
            .replace("мини","mini").replace("promax","pro max")) if suffix else 0)
    if f == SONY:
        m = re.search(r"(?:плейст[еэ]йшн|play ?station|ps|пс)\s*([1-5])(?!\d)", s)
        return int(m[1]) if m else 0
    if f == XBOX:
        m = re.search(r"\b(series|one|360)\s*([sx])?", s)
        return 10*{"series":1, "one":2, "360":3}[m[1]] + {None:0,"s":1,"x":2}[m[2]] if m else 0
    if f == GRAPHICS:
        m = re.search(r"\b(rtx|gtx|rx|рх|ртх|гтх)\s*-?\s*([0-9]{3,4})(?![0-9])(?:\s*(ti|xtx|xt|super|ти))?", s)
        if m:
            prefix = {"rtx":1, "ртх":1, "gtx":2, "гтх":2, "rx":3, "рх":3}[m[1]]
            suffix = {None:0, "ti":1, "ти":1, "xt":2, "xtx":3, "super":4}[m[3]]
            return 100000 * prefix + 10 * int(m[2]) + suffix
    if f == SAMSUNG:
        m = re.search(r"\b([sa])\s*([0-9]{2})(?!\d)", s)
        if m:
            return 100 * (1 if m[1] == "s" else 2) + int(m[2])
    if f == MEMORY:
        m = re.search(r"(?:ddr|ддр)\s*([2-5])", s)
        return int(m[1]) if m else 0
    if f == DRIVE:
        return 1 if "ssd" in s or "ссд" in s else 2 if "hdd" in s else 0
    return 0


@lru_cache(maxsize=60000)
def parse(text, cat):
    s = normalized(text)
    f = family(s, cat)
    flags = (EXTRA * bool(MORE.search(s)) | FAULT * bool(BROKEN.search(s))
             | TEMPLATE * bool(LABEL.search(text)))
    amount, ram = set(), set()
    parts = []
    for m in AMT.finditer(s):
        q = float(m[1].replace(",", ".")) * (1024 if m[2][0] in "тt" else 1)
        if not (0 < q <= 65536):
            continue
        parts.append((q, m))
        flags |= EXPLICIT
        if not s[m.end():].strip(" ,.!;-)"):
            flags |= POSTFIX
    if f == GRAPHICS:
        role = VRAM
        amount = {v for v, _ in parts if 1 <= v <= 96}
    elif f == MEMORY:
        role = RAM
        amount = {v for v, _ in parts if v in ALLOW_RAM}
        m = STICKS.search(s)
        if m and int(m[2]) in ALLOW_RAM:
            one, total = int(m[2]), int(m[2])*int(m[1])
            amount.discard(one)
            amount.add(total)
            flags |= KIT
    elif f in PHONE_FAMILIES + CONSOLES + SYSTEMS + (TABLET, DRIVE):
        role = STORAGE
        mobile = f in PHONE_FAMILIES + (TABLET,)
        if mobile or f in SYSTEMS:
            for m in TWO.finditer(s):
                a, b = int(m[1]), int(m[2])
                if a in ALLOW_RAM and a <= 64 and b in ALLOW_BARE | {32} and b >= 2*a:
                    ram.add(a)
                    amount.add(b)
                    flags |= PAIR
        for v, m in parts:
            hints = s[max(0, m.start()-8):m.start()]
            if f in SYSTEMS + PHONE_FAMILIES + (TABLET,) and v <= 128 and (
                v in ram or RAM_HINT.search(hints) or (v <= (32 if f in SYSTEMS else 16)
                and v in ALLOW_RAM and not STORAGE_HINT.search(hints))):
                ram.add(v)
            else:
                amount.add(v)
        if not amount and (mobile or f in CONSOLES):
            candidates = ALLOW_BARE if mobile else {256, 500, 512, 825, 1000, 1024, 2048}
            amount = {int(m[1]) for m in NUMBER.finditer(s)
                      if int(m[1]) in candidates and not re.match(r"\s*(?:игр|₽|руб|гц|hz|%|мм|дн|gb|гб)", s[m.end():])}
            if amount:
                flags |= BARE
        if f in SYSTEMS and not amount and ram:
            role = RAM
            amount = ram.copy()
    else:
        role = 0
        amount = {v for v, _ in parts}
    if len(amount) > 1:
        flags |= AMBIGUOUS
    qty = next(iter(amount)) if len(amount) == 1 else 0.
    secondary = next(iter(ram)) if len(ram) == 1 else 0.
    kind, oldqty, status = measure(text, cat)
    old = oldqty if kind == GB and not (status & MULTIPLE) else 0.
    return f, role, model(s, f), qty, secondary, flags, old, int(kind != 0)


def checks():
    assert parse("Телефон 8/256", 84)[3:5] == (256, 8)
    assert parse("Samsung Galaxy S21 8 ГБ + 256 ГБ", 84)[3:5] == (256, 8)
    assert parse("iPhone 14 Pro Max 128", 84)[2:4] == parse("Айфон 14 промакс 128 ГБ", 84)[2:4]
    assert parse("ОЗУ DDR4 2×8 ГБ", 101)[1:4] == (RAM, 4, 16)
    assert parse("SSD 1,5 тб", 101)[3] == 1536
    assert parse("RTX 3060 Ti 8 GB", 101)[1:4] == (VRAM, 130601, 8)
    assert parse("PS5 Digital + 500 игр", 97)[3] == 0
    assert parse("Ноутбук ОЗУ 16GB SSD 1TB", 98)[3:5] == (1024, 16)
    assert parse("ПК RTX 3070 8Gb RAM 16ГБ, SSD 512ГБ", 31)[3] == 512
    assert parse("iPhone 15, 128 ГБ / 256 ГБ", 84)[3] == 0
    assert parse("DDR4 2x16 GB 32GB", 101)[3] == 32
    assert parse("Samsung 120 Гц", 84)[3] == 0
