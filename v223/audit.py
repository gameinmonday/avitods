"""Audit ranking offsets from raw text. Only aggregate family statistics are saved."""
import argparse
import hashlib
import json
import re
from types import SimpleNamespace as NS
from v223.context import np, pd, OUT, read
from v223.memory import adjustments as refine
from v223.value import adjustments as initial
from v223.predict import ROOT, raw, offsets, test

DEST = OUT.parent / "audit"
FAMILIES = [
    ("iPhone", r"iphone|айфон|ифон|айфoн"),
    ("Samsung", r"samsung|самсунг|галакси|galaxy"),
    ("Xiaomi", r"xiaomi|сяоми|ксяоми|redmi|редми|poco|поко"),
    ("PlayStation", r"play ?station|плейсте|плейстэ|(?:^| )(?:ps|пс|плэйстейшн) ?[1-5]?\b|дуалшок|dualshock|dualsense"),
    ("Xbox", r"xbox|x box|иксбокс|икс бокс"),
    ("Switch", r"nintendo|нинтендо|switch|свитч"),
    ("Steam Deck", r"steam ?deck|стим ?дек"),
    ("VR", r"quest|oculus|окулус|квест|pico|\bvr\b"),
    ("Graphics", r"видеокарт|\b(?:rtx|gtx|rx|rt|рх|ртх|гтх) ?\d|geforce|radeon|nvidia"),
    ("RAM", r"оператив|озу|ddr[2-5]?|ddr ?[2-5]|ддр"),
    ("Storage", r"ssd|hdd|жестки[йе] диск|ссд|накопител|флешк|флэшк|micro ?sd|nvme|sdxc|карт[аы] памяти"),
    ("Notebook", r"ноутбук|ноут\b|laptop|macbook|макбук|thinkpad"),
    ("Tablets", r"планшет|айпад|ipad|tablet"),
    ("PC", r"компьютер|игровой пк|\bпк\b|системн|моноблок|imac|mac mini"),
    ("Phones", r"телефон|смартфон|google pixel|пиксель|honor|realme|huawei|oneplus|nokia"),
    ("Consoles", r"консол|приставк|портатив"),
]
PATTERNS = [(name, re.compile(p)) for name, p in FAMILIES]
TOKEN = re.compile(r"[а-яa-z0-9]+")


def family(s):
    for name, pattern in PATTERNS:
        if pattern.search(s):
            return name
    return "Other"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(name, record):
    path = DEST / name
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(record, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def archive(key, part):
    return np.load(ROOT / f"cache/{key}_{part}.npy", mmap_mode="r")


def structure(g, part):
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(g))]
    b = NS(starts=starts, sizes=np.diff(np.r_[starts, len(g)]),
           d=NS(group=g, name=part, rows=np.arange(len(g)), item=archive("item", part)))
    return b


class Classifier:
    """Group exact normalized strings in memory only, separately from broad product families."""
    def __init__(self):
        self.labels, self.groups, self.lookup = [], [], {}

    def __call__(self, g, q):
        assert g[0] == len(self.labels)
        for text in q:
            key = " ".join(TOKEN.findall(text.casefold().replace("ё", "е")))
            self.groups.append(self.lookup.setdefault(key, len(self.lookup)))
            self.labels.append(family(key))


def coverage(offset, x, b, cls, part):
    records = []
    grouped = np.array(cls.labels)
    assert len(grouped) == len(b.starts)
    for k, v in offset.items():
        any_change = np.logical_or.reduceat(v > 0, b.starts)
        for label in sorted(set(grouped)):
            ix = grouped == label
            records.append(dict(part=part, model=k, family=label, total=int(ix.sum()),
                                affected=int(any_change[ix].sum())))
    pd.DataFrame(records).to_csv(DEST / f"coverage_{part}.csv", index=False)


def stability(cls, b, x, results):
    t = pd.read_csv(OUT / "per_query.csv.gz", float_precision="round_trip").set_index("query_index")
    anchor = ROOT / "results_v209/combined/per_query.csv.gz"
    t["ref"] = pd.read_csv(anchor, float_precision="round_trip").set_index("query_index").loc[t.index, "joint"]
    t["family"] = np.array(cls.labels)[t.index]
    t["exact"] = np.array(cls.groups)[t.index]
    t["category"] = x.category[b.starts[t.index]]
    np.testing.assert_array_equal(t.day, x.day[b.starts[t.index]])
    rows, extremes = [], []
    for period, frame in [("all", t), ("early", t[t.day < 3]), ("late", t[t.day >= 3])]:
        for model in results:
            changes = frame[model] - frame.ref
            for key in ["family", "exact", "category", "day"]:
                group = changes.groupby(frame[key])
                sums = group.sum()
                excluded = (changes.sum() - sums) / (len(frame) - group.size())
                active = changes.abs() > 1e-14
                changed = active.groupby(frame[key]).sum()
                largest = sums.abs().sort_values(ascending=False)
                extremes.append(dict(period=period, model=model, partition=key, n=len(frame),
                                     delta=changes.mean(), changed=int(active.sum()),
                                     active_groups=int((changed > 0).sum()),
                                     best_gain=sums.max()/len(frame), worst_gain=sums.min()/len(frame),
                                     abs_top5_share=largest.iloc[:5].sum()/largest.sum(),
                                     leave_one_min=excluded.min(), leave_one_max=excluded.max()))
                if key != "family":
                    continue
                for label, values in group:
                    rows.append(dict(period=period, model=model, family=label, n=len(values),
                                     wins=int((values > 1.e-14).sum()), losses=int((values < -1.e-14).sum()),
                                     family_delta=values.mean(), contribution=values.sum()/len(frame),
                                     without=excluded[label]))
    all_rows = pd.DataFrame(rows)
    all_rows.to_csv(DEST / "families.csv", index=False)
    overview = pd.DataFrame(extremes)
    overview.to_csv(DEST / "influence.csv", index=False)
    print(overview[overview.model == "memory"].round(8).to_string(index=False), flush=True)
    print(all_rows[(all_rows.model == "memory") & (all_rows.period == "all")]
          .sort_values("contribution", ascending=False).round(8).to_string(index=False), flush=True)


def audit(part):
    DEST.mkdir(exist_ok=True, parents=True)
    group = archive("g", part)
    b = structure(group, part)
    cls = Classifier()
    x = raw(part, len(group), cls)
    cls.lookup.clear()
    np.testing.assert_array_equal(group, x.group)
    np.testing.assert_array_equal(archive("day", part), x.day)
    for start in range(0, len(group), 200000):
        z = slice(start, min(start + 200000, len(group)))
        ref = archive("X", part)[z]
        np.testing.assert_array_equal(ref[:, 1], x.price[z])
        np.testing.assert_array_equal(ref[:, 3], x.category[z])
        del ref
    print(part, "raw aligned", len(group), len(b.starts), flush=True)
    results = offsets(x)
    coverage(results, x, b, cls, part)
    if part == "test":
        checked = test(b, archive("X", part))
        for k, v in results.items():
            np.testing.assert_array_equal(checked[k], v)
    summary = {}
    for day in sorted(np.unique(x.day)):
        day_slice = np.flatnonzero(x.day == day)
        local = NS(d=NS(group=group[day_slice], name=str(day)))
        if part == "train":
            m = read(local)
            np.testing.assert_array_equal(m["kind"][:, 0] > 0, x.stated[day_slice])
            np.testing.assert_array_equal(m["kind"][:, 1], x.topic[day_slice])
            np.testing.assert_array_equal(m["value"][:, 1], x.amount[day_slice])
            np.testing.assert_array_equal(m["flags"][:, 1], x.flag[day_slice])
        else:
            m = np.zeros((len(day_slice), 2), dtype=[("kind", "u1"), ("value", "<f4"), ("flags", "u1")])
            m["kind"][:, 0] = x.stated[day_slice]
            m["kind"][:, 1] = x.topic[day_slice]
            m["value"][:, 1] = x.amount[day_slice]
            m["flags"][:, 1] = x.flag[day_slice]
        p = x.price[day_slice].astype(float)
        want = refine(local, p, m)
        first = initial(local, p, m)
        np.testing.assert_array_equal(want["union"], np.maximum(first["pareto"], want["memory"]))
        summary[int(day)] = record = dict(rows=len(day_slice))
        for k, v in results.items():
            np.testing.assert_array_equal(want[k], v[day_slice])
            nonzero = v[day_slice] != 0
            counts = dict(rows=int(nonzero.sum()), queries=int(len(np.unique(local.d.group[nonzero]))))
            if part == "train":
                assert counts == json.loads((OUT / f"coverage_{day}.json").read_text())[k]
            record[k] = counts
        print(part, int(day), record, flush=True)
    if part == "train":
        stability(cls, b, x, results)
    paths = ["v223/audit.py", "v223/predict.py", "v223/measures.py", "v223/context.py",
             "v223/memory.py", "v223/value.py"]
    write(f"{part}.json", dict(rows=len(group), queries=len(b.starts), days=summary,
          sources={k: sha(ROOT / k) for k in paths}, csv=sha(ROOT / f"data/{part}.csv.gz"),
          equal_every_row=True, shared_parser="v223/measures.py",
          offset_f8_sha256={k: hashlib.sha256(v.astype("<f8").tobytes()).hexdigest()
                            for k, v in results.items()}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=["train", "test"])
    audit(cli.parse_args().part)
